import { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import AskPanel from "./components/AskPanel.jsx";
import Brief from "./components/Brief.jsx";
import MeetingList from "./components/MeetingList.jsx";
import TranscriptPanel from "./components/TranscriptPanel.jsx";

function describeHealth(health) {
  if (!health) return "Checking local models…";
  if (health.error) return "API is not responding.";
  const { llm = {} } = health;
  let model = `Ollama ${llm.model} ready`;
  if (!llm.reachable) model = "Ollama is not running";
  else if (!llm.model_ready) model = `Ollama is missing ${llm.model}`;
  return `${model} · Zipformer and Whisper local · ${health.meetings} meetings`;
}

export default function App() {
  const [meetings, setMeetings] = useState([]);
  const [selected, setSelected] = useState(null);
  const [meeting, setMeeting] = useState(null);
  const [scope, setScope] = useState("");
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    const payload = await api("/api/meetings");
    const list = payload.meetings || [];
    setMeetings(list);
    return list;
  }, []);

  const selectMeeting = useCallback(async (id) => {
    setSelected(id);
    setScope(id);
    try {
      setMeeting(await api(`/api/meetings/${id}`));
    } catch (err) {
      setError(err.message);
    }
  }, []);

  useEffect(() => {
    refresh()
      .then((list) => list[0] && selectMeeting(list[0].id))
      .catch((err) => setError(err.message));
    api("/api/health")
      .then(setHealth)
      .catch(() => setHealth({ error: true }));
  }, [refresh, selectMeeting]);

  const onIndexed = async (id) => {
    await refresh();
    await selectMeeting(id);
  };

  const onLoadSamples = async () => {
    await api("/api/samples", { method: "POST" });
    await refresh();
  };

  const onRemove = async (id) => {
    await api(`/api/meetings/${id}`, { method: "DELETE" });
    setSelected(null);
    setMeeting(null);
    if (scope === id) setScope("");
    await refresh();
  };

  const onScopeChange = (id) => {
    setScope(id);
    if (id) selectMeeting(id);
  };

  return (
    <>
      <header className="top">
        <p className="mark">Analyze meeting</p>
        <p className="health">{describeHealth(health)}</p>
      </header>
      <div className="layout">
        <div className="work">
          <main className="panel dossier">
            <section className="ingest">
              <TranscriptPanel onIndexed={onIndexed} />
              {error && <p className="meta">{error}</p>}
              <MeetingList
                meetings={meetings}
                selected={selected}
                onSelect={selectMeeting}
                onLoadSamples={onLoadSamples}
              />
            </section>
            <Brief meeting={meeting} onRemove={onRemove} />
          </main>
        </div>
        <AskPanel meetings={meetings} scope={scope} onScopeChange={onScopeChange} />
      </div>
    </>
  );
}
