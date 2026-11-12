import Form from "next/form";
import { Suspense } from "react";

import { SquadTable, byPosition } from "@/components/squad-table";
import { Transfers } from "@/components/transfers";
import { MAX_FREE_TRANSFERS, MAX_TEAM_ID, getAdvice } from "@/services/advice";

// URL input is hostile: accept only plain whole numbers in range, else treat as missing.
function parseIntParam(value: string | string[] | undefined, min: number, max: number): number | undefined {
  if (typeof value !== "string" || !/^\d{1,9}$/.test(value)) return undefined;
  const n = Number(value);
  return n >= min && n <= max ? n : undefined;
}

export default function Home({ searchParams }: PageProps<"/">) {
  return (
    <main className="mx-auto w-full max-w-4xl space-y-8 px-4 py-10">
      <header className="space-y-1">
        <h1 className="text-2xl font-bold">FPL Assistant</h1>
        <p className="text-sm text-zinc-600 dark:text-zinc-400">
          Your best XI, captain and transfers, from predicted points.
        </p>
      </header>
      {/* Cache Components: the header is the static shell; everything that reads the URL streams in. */}
      <Suspense>
        <Search searchParams={searchParams} />
      </Suspense>
    </main>
  );
}

async function Search({ searchParams }: Pick<PageProps<"/">, "searchParams">) {
  const params = await searchParams;
  const teamId = parseIntParam(params.team, 1, MAX_TEAM_ID);
  const freeTransfers = parseIntParam(params.ft, 0, MAX_FREE_TRANSFERS);
  const badTeam = params.team !== undefined && teamId === undefined;

  return (
    <div className="space-y-8">
      <Form action="/" className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-sm">
          FPL team ID
          <input
            name="team"
            inputMode="numeric"
            pattern="\d+"
            required
            defaultValue={teamId ?? ""}
            placeholder="e.g. 123456"
            className="w-40 rounded-md border border-zinc-300 bg-transparent px-3 py-2 dark:border-zinc-700"
          />
        </label>
        <label className="flex flex-col gap-1 text-sm">
          Free transfers (optional)
          <select
            name="ft"
            defaultValue={freeTransfers ?? ""}
            className="w-40 rounded-md border border-zinc-300 bg-transparent px-3 py-2 dark:border-zinc-700"
          >
            <option value="">Estimate for me</option>
            {Array.from({ length: MAX_FREE_TRANSFERS + 1 }, (_, n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>
        </label>
        <button type="submit" className="rounded-md bg-foreground px-4 py-2 text-sm font-medium text-background">
          Get advice
        </button>
      </Form>

      {badTeam && <ErrorBox message={`Team ID must be a whole number from 1 to ${MAX_TEAM_ID}.`} />}
      {teamId !== undefined && (
        // key: show the loading message again on every new search, not just the first one.
        <Suspense key={`${teamId}-${freeTransfers}`} fallback={<p className="text-sm">Working it out, this can take a few seconds…</p>}>
          <Results teamId={teamId} freeTransfers={freeTransfers} />
        </Suspense>
      )}
    </div>
  );
}

async function Results({ teamId, freeTransfers }: { teamId: number; freeTransfers?: number }) {
  const result = await getAdvice(teamId, freeTransfers);
  if (!result.ok) return <ErrorBox message={result.error} />;
  const { advice } = result;
  const xi = advice.squad.filter((p) => p.role === "XI").sort(byPosition);
  const bench = advice.squad.filter((p) => p.role !== "XI");
  return (
    <div className="space-y-8">
      <p className="text-sm text-zinc-600 dark:text-zinc-400">
        Bank £{advice.bank.toFixed(1)}m · {advice.free_transfers} free transfer{advice.free_transfers === 1 ? "" : "s"}
        {advice.free_transfers_estimated && " (estimated)"}
      </p>
      <SquadTable title={`Best XI for GW ${advice.gameweeks[0]}`} players={xi} />
      <SquadTable title="Bench (in order)" players={bench} />
      <Transfers advice={advice} />
    </div>
  );
}

function ErrorBox({ message }: { message: string }) {
  return (
    <p role="alert" className="rounded-md border border-red-300 bg-red-50 px-3 py-2 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
      {message}
    </p>
  );
}
