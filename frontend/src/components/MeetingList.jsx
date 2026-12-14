export default function MeetingList({ meetings, selected, onSelect, onLoadSamples }) {
  return (
    <aside className="library">
      <div className="panel-head">
        <h2>Meetings</h2>
        <button type="button" className="text-btn" onClick={onLoadSamples}>Load samples</button>
      </div>
      <ul className="meeting-list">
        {meetings.length === 0 && <li className="meta">No meetings yet.</li>}
        {meetings.map((meeting) => (
          <li key={meeting.id}>
            <button
              type="button"
              className={`meeting${meeting.id === selected ? " selected" : ""}`}
              onClick={() => onSelect(meeting.id)}
            >
              <strong>{meeting.title}</strong>
              <span>
                {meeting.date ? `${meeting.date} · ` : ""}
                {meeting.turn_count} turns · {(meeting.speakers || []).join(", ")}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
