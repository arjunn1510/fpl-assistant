# Frontend

Step 11: one Next.js page (Next 16, React 19, TypeScript, Tailwind 4). You enter your FPL team ID and see:
- the best XI for the next gameweek, with captain (C) and vice-captain (VC)
- the bench in substitution order
- each player's predicted points, expected minutes, fixture (home / away / double / blank), chance of playing,
  injury news and a "limited data" label
- the transfer options (0, 1 or 2) over the next 3 gameweeks, the recommendation and a reason for each transfer

## How it works
- `app/page.tsx` is a **Server Component**: it runs on the Next.js server, calls the backend there and sends finished
  HTML, so the browser never talks to the API directly.
- The form is `next/form`: submitting it just changes the URL to `/?team=123&ft=1`, and the page reads those values.
  Bookmarking or sharing that URL works.
- `services/advice.ts` is the only place that calls the API (60 s timeout, generic error messages).
- The team ID from the URL is checked (whole number, 1 to 100,000,000) before any request is made.

## Run it
You need the backend API running first (see the root README), then:
```bash
cd frontend
pnpm install
pnpm dev          # http://localhost:3000
```
Set `FPL_API_URL` if the API is not on `http://127.0.0.1:8000`.

Checks: `pnpm lint`, `pnpm exec tsc --noEmit`, `pnpm build`.
