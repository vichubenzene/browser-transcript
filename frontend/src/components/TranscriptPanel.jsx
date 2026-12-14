import { useState } from "react";
import { api, postJson } from "../api.js";
import { useSpeech } from "../hooks/useSpeech.js";

const MODES = [
  ["web", "Web"],
  ["zipformer", "Zipformer"],
  ["whisper", "Whisper"],
];

export default function TranscriptPanel({ onIndexed }) {
  const [text, setText] = useState("");
  const [title, setTitle] = useState("");
  const speech = useSpeech(text, setText);

  const indexText = async () => {
    const body = text.trim();
    if (!body) {
      speech.setStatus("The text box is empty.");
      return;
    }
    try {
      const meeting = await postJson("/api/meetings", { title: title.trim(), text: body });
      speech.resetClock();
      await onIndexed(meeting.id);
    } catch (err) {
      speech.setStatus(err.message);
    }
  };

  const uploadFile = async (event) => {
    const file = event.target.files && event.target.files[0];
    event.target.value = "";
    if (!file) return;
    const body = new FormData();
    body.append("file", file);
    if (title.trim()) body.append("title", title.trim());
    try {
      const meeting = await api("/api/meetings/upload", { method: "POST", body });
      await onIndexed(meeting.id);
    } catch (err) {
      speech.setStatus(err.message);
    }
  };

  return (
    <>
      <div className="panel-head">
        <h2>Transcript</h2>
        <div className="seg" role="group" aria-label="Speech engine">
          {MODES.map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={speech.mode === id ? "on" : ""}
              onClick={() => speech.setMode(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>
      <p className="hint">
        Each Start opens a new line like <code>[00:01:38] Speaker:</code>. Stop ends that turn; Start again stamps a later clock.
        Web is the default. Zipformer writes as you speak. Whisper writes after you stop.
        Index the text when you want it searchable.
      </p>
      <div className="voice-row">
        <button type="button" className={`mic${speech.listening ? " live" : ""}`} onClick={speech.toggle}>
          {speech.listening ? "Stop" : "Start listening"}
        </button>
        <p className="voice-status" aria-live="polite">{speech.status}</p>
      </div>
      <label className="field">
        <span>Title</span>
        <input
          type="text"
          maxLength={200}
          placeholder="Billing sync, 4 March"
          value={title}
          onChange={(event) => setTitle(event.target.value)}
        />
      </label>
      <label className="field">
        <span>Text</span>
        <textarea
          id="transcript"
          rows={7}
          placeholder="[00:01:12] Priya: We decided to use Postgres."
          value={text}
          onChange={(event) => setText(event.target.value)}
        />
      </label>
      <div className="row">
        <button type="button" className="primary" onClick={indexText}>Index this text</button>
        <label className="file-btn">
          Upload .txt
          <input type="file" accept=".txt,text/plain" hidden onChange={uploadFile} />
        </label>
      </div>
      <details>
        <summary>Expected file shape</summary>
        <pre>{`[00:01:12] Priya: We decided to use Postgres.
00:02:02 - Luis: I'll migrate the schema by Thursday.
Mei [00:02:20]: I will confirm the freeze by Wednesday.`}</pre>
        <p className="hint">
          A voice note without clocks is stored as speaker Speaker. Edit the box into the format above before indexing if you want real names and times.
        </p>
      </details>
    </>
  );
}
