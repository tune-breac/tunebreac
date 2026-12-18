export const WORKER_MODELS = {
  reasoning: "o3",
  fallback: "gpt-5-mini",
  codegen: "gpt-5.3-codex",
};

export function buildPayload(prompt) {
  return {
    model: WORKER_MODELS.reasoning,
    temperature: 0.2,
    input: prompt,
  };
}