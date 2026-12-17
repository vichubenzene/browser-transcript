import { useState } from "react";
import { postJson } from "../api.ts";
import type { AnswerPoint, AskResponse, MeetingSummary } from "../types.ts";

interface ThreadEntry {
  id: number;
  question: string;
  pending: boolean;
  payload?: AskResponse;
  error?: string;
}

const SUGGESTIONS = [
  "What did we decide about the database?",
  "What are the action items?",
  "Who is updating the alert rule?",
  "Summarize the checkout incident",
];

function Point({ point }: { point: AnswerPoint }) {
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

function Bubble({ entry }: { entry: ThreadEntry }) {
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
      <p className="a">{pending ? "Thinking…" : error || payload?.answer}</p>
      {payload && (payload.points || []).map((point) => (
        <Point key={`${point.meeting_id}-${point.timestamp}-${point.text}`} point={point} />
      ))}
      {note && <p className="note">{note}</p>}
    </article>
  );
}

interface Props {
  meetings: MeetingSummary[];
  scope: string;
  onScopeChange: (id: string) => void;
}

export default function AskPanel({ meetings, scope, onScopeChange }: Props) {
  const [question, setQuestion] = useState("");
  const [thread, setThread] = useState<ThreadEntry[]>([]);
  const [busy, setBusy] = useState(false);

  const ask = async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    const id = Date.now();
    setBusy(true);
    setThread((items) => [{ id, question: q, pending: true }, ...items]);
    const update = (patch: Partial<ThreadEntry>) =>
      setThread((items) => items.map((item) => (item.id === id ? { ...item, pending: false, ...patch } : item)));
    try {
      update({ payload: await postJson<AskResponse>("/api/ask", { question: q, meeting_id: scope || null }) });
    } catch (err) {
      update({ error: (err as Error).message });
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
