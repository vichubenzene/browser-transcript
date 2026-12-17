import { useCallback, useEffect, useState } from "react";
import { api } from "./api.ts";
import AskPanel from "./components/AskPanel.tsx";
import Brief from "./components/Brief.tsx";
import MeetingList from "./components/MeetingList.tsx";
import TranscriptPanel from "./components/TranscriptPanel.tsx";
import type { Health, MeetingDetail, MeetingSummary } from "./types.ts";

type HealthState = Health | { error: true } | null;

function describeHealth(health: HealthState): string {
  if (!health) return "Checking local models…";
  if ("error" in health) return "API is not responding.";
  const { llm } = health;
  let model = `Ollama ${llm.model} ready`;
  if (!llm.reachable) model = "Ollama is not running";
  else if (!llm.model_ready) model = `Ollama is missing ${llm.model}`;
  return `${model} · Zipformer and Whisper local · ${health.meetings} meetings`;
}

export default function App() {
  const [meetings, setMeetings] = useState<MeetingSummary[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [meeting, setMeeting] = useState<MeetingDetail | null>(null);
  const [scope, setScope] = useState("");
  const [health, setHealth] = useState<HealthState>(null);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    const payload = await api<{ meetings?: MeetingSummary[] }>("/api/meetings");
    const list = payload.meetings || [];
    setMeetings(list);
    return list;
  }, []);

  const selectMeeting = useCallback(async (id: string) => {
    setSelected(id);
    setScope(id);
    try {
      setMeeting(await api<MeetingDetail>(`/api/meetings/${id}`));
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    refresh()
      .then((list) => list[0] && selectMeeting(list[0].id))
      .catch((err: Error) => setError(err.message));
    api<Health>("/api/health")
      .then(setHealth)
      .catch(() => setHealth({ error: true }));
  }, [refresh, selectMeeting]);

  const onIndexed = async (id: string) => {
    await refresh();
    await selectMeeting(id);
  };

  const onLoadSamples = async () => {
    await api("/api/samples", { method: "POST" });
    await refresh();
  };

  const onRemove = async (id: string) => {
    await api(`/api/meetings/${id}`, { method: "DELETE" });
    setSelected(null);
    setMeeting(null);
    if (scope === id) setScope("");
    await refresh();
  };

  const onScopeChange = (id: string) => {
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
