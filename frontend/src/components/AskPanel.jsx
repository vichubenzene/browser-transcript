import { useState } from "react";
import { postJson } from "../api.js";

const SUGGESTIONS = [
  "What did we decide about the database?",
  "What are the action items?",
  "Who is updating the alert rule?",
  "Summarize the checkout incident",
];

function Point({ point }) {
  const bits = [point.speaker, point.timestamp, point.meeting_title].filter(Boolean);
  if (point.owner && point.owner !== point.speaker) bits.push(`owner ${point.owner}`);
  if (point.due) bits.push(`due ${point.due}`);
  return (
    <p className="point">
      <span className="who">{bits.join(" · ")}</span>
      {point.text}
    </p>
  );
}

function Bubble({ entry }) {
  const { question, payload, error, pending } = entry;
  let note = null;
  if (payload) {
    note = payload.grounded
      ? `Answered by ${payload.phrased_by} · cited lines are quoted from the transcript`
      : "No matching lines";
  }
  return (
    <article className="bubble">
      <p className="q">{question}</p>
      <p className="a">{pending ? "Thinking…" : error || payload.answer}</p>
      {payload && (payload.points || []).map((point) => (
        <Point key={`${point.meeting_id}-${point.timestamp}-${point.text}`} point={point} />
      ))}
      {note && <p className="note">{note}</p>}
    </article>
  );
}

export default function AskPanel({ meetings, scope, onScopeChange }) {
  const [question, setQuestion] = useState("");
  const [thread, setThread] = useState([]);
  const [busy, setBusy] = useState(false);

  const ask = async (text) => {
    const q = text.trim();
    if (!q || busy) return;
    const id = Date.now();
    setBusy(true);
    setThread((items) => [{ id, question: q, pending: true }, ...items]);
    const update = (patch) =>
      setThread((items) => items.map((item) => (item.id === id ? { ...item, pending: false, ...patch } : item)));
    try {
      update({ payload: await postJson("/api/ask", { question: q, meeting_id: scope || null }) });
    } catch (err) {
      update({ error: err.message });
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="panel ask">
      <div className="panel-head">
        <h2>Ask</h2>
      </div>
      <label className="field light">
        <span>Scope</span>
        <select value={scope} onChange={(event) => onScopeChange(event.target.value)}>
          <option value="">All meetings</option>
          {meetings.map((meeting) => (
            <option key={meeting.id} value={meeting.id}>{meeting.title}</option>
          ))}
        </select>
      </label>
      <div className="chips">
        {SUGGESTIONS.map((text) => (
          <button
            key={text}
            type="button"
            className="chip"
            onClick={() => { setQuestion(text); ask(text); }}
          >
            {text}
          </button>
        ))}
      </div>
      <form onSubmit={(event) => { event.preventDefault(); ask(question); }}>
        <label className="sr" htmlFor="question">Question</label>
        <textarea
          id="question"
          rows={3}
          placeholder="What did we decide about the database?"
          required
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
        />
        <button type="submit" className="primary" disabled={busy}>Ask the transcript</button>
      </form>
      <div className="thread" aria-live="polite">
        {thread.map((entry) => <Bubble key={entry.id} entry={entry} />)}
      </div>
    </section>
  );
}
