use std::{
    env, fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

use anyhow::{Context, Result, anyhow};
use clap::Parser;
use grammers_client::{Client, tl::enums::Message};
use grammers_mtsender::SenderPool;
use grammers_session::{storages::SqliteSession, types::PeerRef};
use serde::Serialize;
use tempfile::NamedTempFile;

#[derive(Parser)]
#[command(about = "Collect forwarded Telegram text as JSONL")]
struct Args {
    #[arg(long, default_value = "data/raw/messages.jsonl")]
    output: PathBuf,

    #[arg(long, default_value = "data/telegram.session")]
    session: PathBuf,

    #[arg(
        long,
        default_value_t = 0,
        help = "Stop after this many records; zero means all"
    )]
    limit: usize,

    #[arg(long, help = "Scan through this message ID even across gaps")]
    max_id: Option<i32>,

    #[arg(
        long,
        default_value_t = 11,
        help = "Without --max-id, stop after this many consecutive missing message IDs"
    )]
    max_empty_run: usize,
}

struct Config {
    api_id: i32,
    api_hash: String,
    bot_token: String,
    chat_name: String,
}

impl Config {
    fn from_env() -> Result<Self> {
        Ok(Self {
            api_id: required_env("API_ID")?
                .parse()
                .context("API_ID must be an integer")?,
            api_hash: required_env("API_HASH")?,
            bot_token: required_env("BOT_TOKEN")?,
            chat_name: required_env("CHAT_NAME")?,
        })
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct MessageRecord<'a> {
    id: i32,
    text: &'a str,
    is_forwarded: bool,
}

fn required_env(name: &str) -> Result<String> {
    let value = env::var(name).with_context(|| format!("Missing environment variable {name}"))?;
    if value.trim().is_empty() {
        return Err(anyhow!("Environment variable {name} is empty"));
    }
    Ok(value)
}

fn clean_record(id: i32, text: &str, is_forwarded: bool) -> Option<MessageRecord<'_>> {
    let text = text.trim();
    if !is_forwarded || text.is_empty() {
        return None;
    }
    Some(MessageRecord {
        id,
        text,
        is_forwarded,
    })
}

async fn connect(config: &Config, session_path: &Path) -> Result<(Client, PeerRef)> {
    if let Some(parent) = session_path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("Failed to create {}", parent.display()))?;
    }
    let session = Arc::new(
        SqliteSession::open(session_path)
            .await
            .context("Failed to load Telegram session")?,
    );
    let pool = SenderPool::new(session, config.api_id);
    let client = Client::new(pool.handle);
    tokio::spawn(pool.runner.run());
    client
        .bot_sign_in(&config.bot_token, &config.api_hash)
        .await
        .map_err(|error| anyhow!("Telegram authorization failed: {error:?}"))?;
    let chat = client
        .resolve_username(&config.chat_name)
        .await
        .context("Failed to resolve Telegram chat")?
        .ok_or_else(|| anyhow!("Telegram chat could not be resolved"))?
        .to_ref()
        .await
        .map_err(|error| anyhow!("Failed to create a Telegram peer reference: {error}"))?
        .ok_or_else(|| anyhow!("Telegram chat has no access hash"))?;
    Ok((client, chat))
}

fn message_id_batch(next_id: i32, max_id: Option<i32>) -> Vec<i32> {
    let last_id = max_id.map_or_else(
        || next_id.saturating_add(99),
        |max_id| next_id.saturating_add(99).min(max_id),
    );
    (next_id..=last_id).collect()
}

struct History<W> {
    writer: W,
    accepted: usize,
    consecutive_missing: usize,
}

impl<W: Write> History<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            accepted: 0,
            consecutive_missing: 0,
        }
    }

    fn observe(&mut self, message: Option<&Message>) -> Result<()> {
        match message {
            None | Some(Message::Empty(_)) => self.consecutive_missing += 1,
            Some(Message::Service(_)) => self.consecutive_missing = 0,
            Some(Message::Message(post)) => {
                self.record(post.id, &post.message, post.fwd_from.is_some())?;
            }
        }
        Ok(())
    }

    fn record(&mut self, id: i32, text: &str, is_forwarded: bool) -> Result<()> {
        self.consecutive_missing = 0;
        if let Some(record) = clean_record(id, text, is_forwarded) {
            serde_json::to_writer(&mut self.writer, &record).context("Failed to encode message")?;
            self.writer
                .write_all(b"\n")
                .context("Failed to write message")?;
            self.accepted += 1;
        }
        Ok(())
    }

    fn should_stop_early(&self, max_id: Option<i32>, limit: usize, max_empty_run: usize) -> bool {
        (max_id.is_none() && self.consecutive_missing >= max_empty_run)
            || (limit != 0 && self.accepted >= limit)
    }
}

struct Collection<'a> {
    history: History<BufWriter<NamedTempFile>>,
    output: &'a Path,
}

impl<'a> Collection<'a> {
    fn create(output: &'a Path) -> Result<Self> {
        let parent = output.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create {}", parent.display()))?;
        let file = NamedTempFile::new_in(parent)
            .with_context(|| format!("Failed to stage output in {}", parent.display()))?;
        Ok(Self {
            history: History::new(BufWriter::new(file)),
            output,
        })
    }

    fn publish(self) -> Result<usize> {
        if self.history.accepted == 0 {
            return Err(anyhow!("No forwarded text messages were found"));
        }
        let file = self
            .history
            .writer
            .into_inner()
            .context("Failed to flush message file")?;
        file.as_file()
            .sync_all()
            .context("Failed to sync message file")?;
        file.persist(self.output)
            .with_context(|| format!("Failed to replace {}", self.output.display()))?;
        Ok(self.history.accepted)
    }
}

async fn collect(client: &Client, chat: PeerRef, args: &Args) -> Result<usize> {
    if args.max_id.is_some_and(|max_id| max_id <= 0) {
        return Err(anyhow!("Maximum message ID must be greater than zero"));
    }
    if args.max_empty_run == 0 {
        return Err(anyhow!("Maximum empty run must be greater than zero"));
    }

    let mut collection = Collection::create(&args.output)?;
    let history = &mut collection.history;
    let mut next_id = 1_i32;
    'history: loop {
        let ids = message_id_batch(next_id, args.max_id);
        let Some(&last_id) = ids.last() else {
            break;
        };
        let messages = client
            .get_messages_by_id(chat, &ids)
            .await
            .context("Failed to read chat messages by ID")?;

        for message in messages {
            history.observe(message.as_ref().map(|message| &message.raw))?;
            if history.should_stop_early(args.max_id, args.limit, args.max_empty_run) {
                break 'history;
            }
        }

        if last_id == i32::MAX {
            break;
        }
        next_id = last_id + 1;
    }
    collection.publish()
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    let args = Args::parse();
    let config = Config::from_env()?;
    let (client, chat) = connect(&config, &args.session).await?;
    if let Some(max_id) = args.max_id {
        println!("Scanning message IDs 1 through {max_id}");
    } else {
        println!("Scanning message IDs from 1 until history ends");
    }
    let count = tokio::select! {
        biased;
        interrupted = tokio::signal::ctrl_c() => {
            interrupted.context("Failed to listen for Ctrl-C")?;
            return Err(anyhow!("Collection interrupted"));
        }
        result = collect(&client, chat, &args) => result?,
    };
    println!("Collected {count} forwarded text messages");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{fs, io::Write};

    use grammers_client::tl::types::MessageEmpty;

    use super::{Collection, History, Message, MessageRecord, clean_record, message_id_batch};

    #[test]
    fn keeps_forwarded_non_empty_text() {
        assert_eq!(
            clean_record(7, "  hello  ", true),
            Some(MessageRecord {
                id: 7,
                text: "hello",
                is_forwarded: true,
            })
        );
    }

    #[test]
    fn rejects_non_forwarded_or_empty_text() {
        assert_eq!(clean_record(7, "hello", false), None);
        assert_eq!(clean_record(7, " \n ", true), None);
    }

    #[test]
    fn scans_a_batch_past_the_stale_read_marker() {
        let ids = message_id_batch(1301, None);

        assert_eq!(ids.first(), Some(&1301));
        assert_eq!(ids.last(), Some(&1400));
        assert!(ids.contains(&1348));
    }

    #[test]
    fn caps_a_batch_at_an_explicit_maximum() {
        let ids = message_id_batch(1301, Some(1348));

        assert_eq!(ids.last(), Some(&1348));
    }

    #[test]
    fn includes_the_largest_message_id_without_wrapping() {
        assert_eq!(
            message_id_batch(i32::MAX - 1, None),
            [i32::MAX - 1, i32::MAX]
        );
    }

    #[test]
    fn bounded_scan_crosses_gaps_but_respects_the_record_limit() {
        let mut history = History::new(Vec::new());
        for _ in 0..3 {
            history.observe(None).unwrap();
            assert!(!history.should_stop_early(Some(5), 1, 2));
        }

        history.record(4, "hello", true).unwrap();
        assert_eq!(
            history.writer,
            b"{\"id\":4,\"text\":\"hello\",\"is_forwarded\":true}\n"
        );
        assert!(!history.should_stop_early(Some(5), 0, 2));
        assert!(history.should_stop_early(Some(5), 1, 2));
    }

    #[test]
    fn discovery_counts_only_consecutive_missing_ids() {
        let mut history = History::new(std::io::sink());
        for (id, text, forwarded) in [(2, "", true), (4, " \n ", true), (6, "ordinary", false)] {
            history.observe(None).unwrap();
            assert!(!history.should_stop_early(None, 1, 2));
            history.record(id, text, forwarded).unwrap();
        }
        assert_eq!(history.accepted, 0);

        history.observe(None).unwrap();
        assert!(!history.should_stop_early(None, 1, 2));
        history
            .observe(Some(&Message::Empty(MessageEmpty {
                id: 8,
                peer_id: None,
            })))
            .unwrap();
        assert!(history.should_stop_early(None, 1, 2));
    }

    #[test]
    fn incomplete_record_propagates_write_error_without_counting_it() {
        let mut bytes = [0; 4];
        let mut history = History::new(&mut bytes[..]);
        assert!(history.record(1, "hello", true).is_err());
        assert!(!history.should_stop_early(None, 1, 2));
    }

    #[test]
    fn only_a_completed_nonempty_scan_replaces_the_dataset() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("messages.jsonl");
        fs::write(&output, b"previous\n").unwrap();

        let mut scan = Collection::create(&output).unwrap();
        scan.history.record(3, "  first\r\nline  ", true).unwrap();
        scan.history.writer.flush().unwrap();

        let mut abandoned = Collection::create(&output).unwrap();
        abandoned.history.record(1, "unfinished", true).unwrap();
        drop(abandoned);
        let empty = Collection::create(&output).unwrap();
        assert!(empty.publish().is_err());
        assert_eq!(fs::read(&output).unwrap(), b"previous\n");

        scan.history.record(4, "ordinary", false).unwrap();
        scan.history.record(5, "héllo \"again\"", true).unwrap();
        assert_eq!(scan.publish().unwrap(), 2);
        assert_eq!(
            fs::read_to_string(&output).unwrap(),
            concat!(
                "{\"id\":3,\"text\":\"first\\r\\nline\",\"is_forwarded\":true}\n",
                "{\"id\":5,\"text\":\"héllo \\\"again\\\"\",\"is_forwarded\":true}\n",
            )
        );
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
