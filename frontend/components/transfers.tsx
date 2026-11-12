import type { Advice } from "@/services/advice";

export function Transfers({ advice }: { advice: Advice }) {
  const { options, recommended_transfers: best, reasons, gameweeks } = advice;
  return (
    <section className="space-y-3">
      <h2 className="text-lg font-semibold">Transfers (GW {gameweeks.join(", ")})</h2>
      <p className="text-sm">
        {best === 0
          ? "Recommendation: keep your team, no transfer gains enough."
          : `Recommendation: make ${best} transfer${best > 1 ? "s" : ""}.`}
      </p>
      {reasons.length > 0 && (
        <ul className="list-disc space-y-1 pl-5 text-sm">
          {reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
      <div className="overflow-x-auto rounded-lg border border-zinc-200 dark:border-zinc-800">
        <table className="w-full text-sm">
          <thead className="bg-zinc-100 text-left text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
            <tr>
              <th className="px-3 py-2">Transfers</th>
              <th className="px-3 py-2 text-right">Pred pts</th>
              <th className="px-3 py-2 text-right">Hit</th>
              <th className="px-3 py-2 text-right">Net</th>
              <th className="px-3 py-2 text-right">vs no transfer</th>
            </tr>
          </thead>
          <tbody>
            {options.map((o) => (
              <tr
                key={o.transfers}
                className={`border-t border-zinc-200 dark:border-zinc-800 ${o.transfers === best ? "font-semibold" : ""}`}
              >
                <td className="px-3 py-2">{o.transfers}{o.transfers === best && " ✓"}</td>
                <td className="px-3 py-2 text-right tabular-nums">{o.points.toFixed(1)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{o.hit ? `−${o.hit}` : "0"}</td>
                <td className="px-3 py-2 text-right tabular-nums">{o.net.toFixed(1)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{o.gain > 0 ? "+" : ""}{o.gain.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
