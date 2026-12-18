import openai

client = openai.OpenAI()


def run_legacy_chat(prompt: str):
    return client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        top_p=0.95,
        logprobs=True,
        top_logprobs=3,
    )


def run_finetuned_classifier(text: str):
    return client.chat.completions.create(
        model="ft:gpt-4o-2024-08-06:acme-corp:support-router:9XyZ12Ab",
        messages=[{"role": "user", "content": text}],
    )