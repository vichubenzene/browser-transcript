export interface ExtractedItem {
  speaker: string;
  timestamp: string;
  seconds: number;
  text: string;
  meeting_id: string;
  meeting_title: string;
  owner?: string;
  due?: string;
}

export interface MeetingSummary {
  id: string;
  title: string;
  date: string;
  source_name: string;
  created_at: string;
  turn_count: number;
  chunk_count: number;
  speakers: string[];
  timed: boolean;
  decisions: ExtractedItem[];
  actions: ExtractedItem[];
}

export interface MeetingDetail extends MeetingSummary {
  transcript: string;
}

export interface AnswerPoint {
  speaker: string;
  timestamp: string;
  text: string;
  meeting_id: string;
  meeting_title: string;
  owner: string;
  due: string;
  kind: string;
}

export interface AskResponse {
  answer: string;
  intent: string;
  grounded: boolean;
  points: AnswerPoint[];
  phrased_by: string;
  meeting_id: string | null;
}

export interface LlmStatus {
  reachable: boolean;
  model: string;
  model_ready: boolean;
}

export interface Health {
  status: string;
  meetings: number;
  llm: LlmStatus;
}
