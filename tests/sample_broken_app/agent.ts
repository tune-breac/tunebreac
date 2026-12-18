import Anthropic from "@anthropic-ai/sdk";

const anthropic = new Anthropic();

export async function summarizeTicket(ticket: string) {
  return anthropic.messages.create({
    model: "claude-sonnet-4-5-20250929",
    max_tokens: 1024,
    temperature: 0.3,
    top_k: 40,
    messages: [{ role: "user", content: ticket }],
  });
}

export async function deepAudit(payload: string) {
  return anthropic.messages.create({
    model: "claude-opus-4-5",
    max_tokens: 4096,
    messages: [{ role: "user", content: payload }],
  });
}