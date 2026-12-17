export async function api<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  let payload: unknown = null;
  try { payload = await response.json(); } catch (_err) { payload = null; }
  if (!response.ok) {
    const body = payload as { detail?: unknown; message?: unknown } | null;
    const detail = body && (body.detail || body.message);
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return payload as T;
}

export const postJson = <T>(url: string, body: unknown): Promise<T> =>
  api<T>(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
