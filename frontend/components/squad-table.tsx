import type { SquadPlayer } from "@/services/advice";

const POSITION_ORDER = { GK: 0, DEF: 1, MID: 2, FWD: 3 };

export function SquadTable({ title, players }: { title: string; players: SquadPlayer[] }) {
  return (
    <section className="space-y-2">
      <h2 className="text-lg font-semibold">{title}</h2>
      <div className="overflow-x-auto rounded-lg border border-zinc-200 dark:border-zinc-800">
        <table className="w-full text-sm">
          <thead className="bg-zinc-100 text-left text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
            <tr>
              <th className="px-3 py-2">Player</th>
              <th className="px-3 py-2">Pos</th>
              <th className="px-3 py-2 text-right">Pred pts</th>
              <th className="px-3 py-2 text-right">Exp mins</th>
              <th className="px-3 py-2 text-right">Fixtures</th>
              <th className="px-3 py-2 text-right">Chance</th>
              <th className="px-3 py-2 text-right">Price</th>
            </tr>
          </thead>
          <tbody>
            {players.map((p) => (
              <tr key={p.element} className="border-t border-zinc-200 align-top dark:border-zinc-800">
                <td className="px-3 py-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-medium">{p.name}</span>
                    {p.captain && <Badge className="bg-amber-400 text-black">C</Badge>}
                    {p.vice_captain && <Badge className="bg-zinc-300 text-black">VC</Badge>}
                    {p.role !== "XI" && <Badge className="bg-zinc-200 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">{p.role}</Badge>}
                    {p.limited_data && <Badge className="bg-sky-100 text-sky-800 dark:bg-sky-950 dark:text-sky-200">limited data</Badge>}
                  </div>
                  {p.news && <p className="mt-0.5 text-xs text-red-600 dark:text-red-400">{p.news}</p>}
                </td>
                <td className="px-3 py-2">{p.position}</td>
                <td className="px-3 py-2 text-right tabular-nums">{p.pred_points.toFixed(1)}</td>
                <td className="px-3 py-2 text-right tabular-nums">{Math.round(p.exp_minutes)}</td>
                <td className="px-3 py-2 text-right tabular-nums">
                  {p.n_fixtures === 0 ? "blank" : p.n_fixtures === 2 ? "double" : p.n_home ? "home" : "away"}
                </td>
                <td className={`px-3 py-2 text-right tabular-nums ${p.availability < 1 ? "text-red-600 dark:text-red-400" : ""}`}>
                  {Math.round(p.availability * 100)}%
                </td>
                <td className="px-3 py-2 text-right tabular-nums">£{p.price.toFixed(1)}m</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Badge({ className, children }: { className: string; children: React.ReactNode }) {
  return <span className={`rounded px-1.5 py-0.5 text-xs font-semibold ${className}`}>{children}</span>;
}

export const byPosition = (a: SquadPlayer, b: SquadPlayer) => POSITION_ORDER[a.position] - POSITION_ORDER[b.position];
