# AI Interview Coach

A mock-interview app for entry-level **Product Manager** and **AI PM** candidates. An AI interviewer asks a question, listens to your answer, then asks smart follow-ups based on what you actually said. When you finish, you get a scored report with specific feedback.

**Who it's for:** students and early-career candidates practicing PM interviews. **Who it's useful to as a recruiter:** a working example of a multi-step LLM agent (LangGraph) with retrieval, cost controls, and a full-stack deployment.

## Live demo

- **Link:** https://ai-interviewer-red-seven.vercel.app
- **Invite code (needed to sign up):** `COACH-DE71E5`

> Everything runs on Vercel. The very first request after a quiet period can take a few extra seconds (serverless cold start).

## Try it in 2 minutes

1. Open the live link and choose **Create an Account**. Use any email and an 8+ character password, and enter the invite code above.
2. Start a new interview and pick **Short**.
3. Answer 2–3 questions in a few sentences each (each AI reply takes roughly 5–10 seconds).
4. Click **End interview** and open the evaluation. Scoring takes about 10–30 seconds.

## How it works

- **Interviewer:** a LangGraph agent that analyzes each answer, tracks coverage and difficulty, and decides the next question.
- **Knowledge base:** 245 interview-guidance chunks, embedded and retrieved per turn.
- **Evaluation:** rubric-based scoring across several dimensions with evidence quotes.
- **Stack:** FastAPI (Vercel Python function) + SQLAlchemy + Neon Postgres, React + Vite frontend, OpenAI `gpt-5-nano`. Frontend and API share one domain.

## Cost

Under **1 cent for a short interview** in my test (3 turns cost about $0.001, plus a small evaluation cost). Each interview also has a built-in per-session cost cap ($0.50).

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

Locally (SQLite) the database and interview corpus are set up automatically on start.

## Deploy (Vercel only)

`vercel.json` builds the frontend and serves the API from `api/index.py` (a Python serverless function) on the same domain. Create a Neon Postgres database from Vercel's Storage tab, set the environment variables below, then open `/api/admin/setup?token=<AIC_SETUP_TOKEN>` **once** to create tables and embed the 245-chunk corpus.

Env vars: `OPENAI_API_KEY`, `AIC_OPENAI_API_KEY`, `AIC_INVITE_CODE`, `AIC_SESSION_SECRET_KEY`, `AIC_SETUP_TOKEN`, `AIC_COOKIE_SECURE=true` (`DATABASE_URL` is added by the Neon integration).
