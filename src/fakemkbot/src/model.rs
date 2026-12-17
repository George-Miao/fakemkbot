use std::{path::Path, process::Stdio};

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{Child, ChildStdin, ChildStdout, Command},
};

#[derive(Serialize)]
struct Request<'a> {
    prompt: &'a str,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Reply {
    Ready,

    #[serde(rename = "result")]
    Generated {
        text: String,
    },

    Error {
        message: String,
    },
}

pub struct Model {
    command: Command,
    worker: Option<Worker>,
}

impl Model {
    pub async fn spawn(adapter: &Path) -> Result<Self> {
        let mut command = Command::new("uv");
        command
            .args(["run", "--no-sync", "fakemkbot-worker", "--adapter"])
            .arg(adapter);
        Self::start(command).await
    }

    async fn start(mut command: Command) -> Result<Self> {
        let worker = Worker::spawn(&mut command).await?;
        Ok(Self {
            command,
            worker: Some(worker),
        })
    }

    pub async fn generate(&mut self, prompt: &str) -> Result<String> {
        // Only put the worker back after a complete, matching reply. A failed
        // or cancelled exchange must not leak its response into the next query.
        let mut worker = if let Some(mut worker) = self.worker.take()
            && worker
                .child
                .try_wait()
                .context("Failed to check model worker")?
                .is_none()
        {
            worker
        } else {
            Worker::spawn(&mut self.command).await?
        };

        let result = match worker.request(prompt).await? {
            Reply::Generated { text } if !text.trim().is_empty() => Ok(text),
            Reply::Generated { .. } => Err(anyhow!("Model worker generated empty text")),
            Reply::Error { message } => Err(anyhow!("Model worker failed: {message}")),
            Reply::Ready => return Err(anyhow!("Model worker sent an unexpected ready reply")),
        };
        self.worker = Some(worker);
        result
    }
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
}

impl Worker {
    async fn spawn(command: &mut Command) -> Result<Self> {
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);

        let mut child = command.spawn().context("Failed to start model worker")?;
        let stdin = child
            .stdin
            .take()
            .context("Model worker has no standard input")?;
        let stdout = child
            .stdout
            .take()
            .context("Model worker has no standard output")?;
        let mut worker = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout).lines(),
        };

        match worker.read_reply().await? {
            Reply::Ready => Ok(worker),
            reply => Err(anyhow!(
                "Model worker sent an invalid startup reply: {reply:?}"
            )),
        }
    }

    async fn request(&mut self, prompt: &str) -> Result<Reply> {
        let mut request =
            serde_json::to_vec(&Request { prompt }).context("Failed to encode model request")?;
        request.push(b'\n');
        self.stdin
            .write_all(&request)
            .await
            .context("Failed to write model request")?;
        self.stdin
            .flush()
            .await
            .context("Failed to flush model request")?;

        self.read_reply().await
    }

    async fn read_reply(&mut self) -> Result<Reply> {
        let line = self
            .stdout
            .next_line()
            .await
            .context("Failed to read model worker reply")?
            .context("Model worker stopped")?;
        decode_reply(&line)
    }
}

fn decode_reply(line: &str) -> Result<Reply> {
    serde_json::from_str(line).context("Model worker sent invalid JSON")
}

#[cfg(test)]
mod tests {
    use super::{Reply, decode_reply};

    #[test]
    fn decodes_unicode_result() {
        assert_eq!(
            decode_reply(r#"{"type":"result","text":"太有创意了"}"#).unwrap(),
            Reply::Generated {
                text: "太有创意了".into(),
            }
        );
    }

    #[test]
    fn rejects_unknown_reply_type() {
        assert!(decode_reply(r#"{"type":"other"}"#).is_err());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn replaces_broken_workers_but_keeps_serving_after_request_errors() {
        let mut command = tokio::process::Command::new("sh");
        command.args(["-c", r#"
            echo '{"type":"ready"}'
            count=0
            while IFS= read -r request; do
                count=$((count + 1))
                case "$request" in
                    '{"prompt":"reject"}') echo '{"type":"error","message":"rejected"}' ;;
                    '{"prompt":"exit"}') exit 1 ;;
                    '{"prompt":"invalid"}') echo 'not JSON'; echo '{"type":"result","text":"stale"}' ;;
                    *) printf '{"type":"result","text":"%d"}\n' "$count" ;;
                esac
            done
        "#]);
        let mut model = super::Model::start(command).await.unwrap();
        assert_eq!(model.generate("first").await.unwrap(), "1");
        let error = model.generate("reject").await.unwrap_err();
        assert!(error.to_string().contains("rejected"));
        assert_eq!(model.generate("next").await.unwrap(), "3");

        for prompt in ["exit", "invalid"] {
            assert!(model.generate(prompt).await.is_err());
            assert_eq!(model.generate("next").await.unwrap(), "1");
        }
    }
}
