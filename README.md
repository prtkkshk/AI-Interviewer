# AI Interview Coach

A mock-interview app for entry-level **Product Manager** and **AI PM** candidates. An AI interviewer asks a question, listens to your answer, then asks smart follow-ups based on what you actually said. When you finish, you get a scored report with specific feedback.

**Who it's for:** students and early-career candidates practicing PM interviews. **Who it's useful to as a recruiter:** a working example of a multi-step LLM agent (LangGraph) with retrieval, cost controls, and a full-stack deployment.

## Live demo

- **Link:** LIVE_LINK_HERE
- **Invite code (needed to sign up):** `COACH-DE71E5`

> The backend runs on a free server that sleeps when idle. The **first load can take ~1 minute**; after that it's fast.

## Try it in 2 minutes

1. Open the live link and choose **Create an Account**. Use any email and an 8+ character password, and enter the invite code above.
2. Start a new interview and pick **Short**.
3. Answer 2–3 questions in a few sentences each (each AI reply takes roughly 20–30 seconds).
4. Click **End interview** and open the evaluation. Scoring takes about 1–2 minutes.

## How it works

- **Interviewer:** a LangGraph agent that analyzes each answer, tracks coverage and difficulty, and decides the next question.
- **Knowledge base:** 245 interview-guidance chunks, embedded and retrieved per turn.
- **Evaluation:** rubric-based scoring across several dimensions with evidence quotes.
- **Stack:** FastAPI + SQLAlchemy (Postgres) backend, React + Vite frontend, OpenAI `gpt-5-nano`.

## Cost

About **$0.002 per answered question**, so roughly **2–5 cents for a full short interview** including the evaluation. The deployment has a hard **$2/day** total spend limit; when it's reached, users see a friendly "come back tomorrow" message.

## Run locally

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate      # Windows; use source .venv/bin/activate on Mac/Linux
pip install -e .
cp .env.example .env        # then put your OpenAI key in .env
uvicorn app.main:app --port 8020
```

```bash
cd frontend
npm install
npm run dev                 # http://localhost:5183
```

The interview corpus is loaded and embedded automatically on server start.

## Deploy

`render.yaml` (backend + Postgres) and `frontend/vercel.json` (frontend, forwards `/api` to the backend) are included. Key environment variables: `AIC_OPENAI_API_KEY`, `AIC_INVITE_CODE`, `AIC_DAILY_SPEND_LIMIT_USD` (default 2), `AIC_COOKIE_SECURE=true`, `AIC_SESSION_SECRET_KEY`.
