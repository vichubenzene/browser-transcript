import type { ExtractedItem, MeetingDetail } from "../types.ts";

function Card({ heading, items, isAction }: { heading: string; items: ExtractedItem[]; isAction: boolean }) {
  return (
    <article className="card">
      <p className="kicker">{heading}</p>
      {items.length === 0 && <p>None detected.</p>}
      {items.map((item) => {
        let label = `${item.speaker} · ${item.timestamp}`;
        if (isAction && item.owner && item.owner !== item.speaker) label += ` · owner ${item.owner}`;
        if (isAction && item.due) label += ` · by ${item.due}`;
        return (
          <p key={`${item.timestamp}-${item.text}`}>
            <strong>{label}</strong> — {item.text}
          </p>
        );
      })}
    </article>
  );
}

interface Props {
  meeting: MeetingDetail | null;
  onRemove: (id: string) => void;
}

export default function Brief({ meeting, onRemove }: Props) {
  if (!meeting) {
    return (
      <section className="brief">
        <p className="empty">Select a meeting to see its decisions, action items, and transcript.</p>
      </section>
    );
  }
  const clock = meeting.timed
    ? "Timestamps from the file"
    : "No timestamps in the source — clocks were filled in";
  return (
    <section className="brief">
      <div className="panel-head">
        <h2>{meeting.title}</h2>
      </div>
      <p className="meta">{meeting.date || "Undated"} · {clock}</p>
      <div className="cards">
        <Card heading="Decisions" items={meeting.decisions || []} isAction={false} />
        <Card heading="Action items" items={meeting.actions || []} isAction />
      </div>
      <h3>Transcript</h3>
      <pre className="transcript-view">{meeting.transcript || ""}</pre>
      <button type="button" className="danger" onClick={() => onRemove(meeting.id)}>
        Remove this meeting
      </button>
    </section>
  );
}
