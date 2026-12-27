import { useState } from "react";
import { fmt, type Context } from "./api";

export default function Experience({ run }: Context) {
  const [selection, choose] = useState(0);
  const entries = run.rows.filter((r) => r.Contract);
  const row = entries[selection];
  if (!row)
    return (
      <div className="panel feature">
        <h2>Release history</h2>
        <p className="hint">
          The calendar year measures departures before the star rating is
          published. Review the Evidence tab for each year’s errors.
        </p>
      </div>
    );
  const cutoff = Number(run.params.risk_cutoff);
  return (
    <section className="panel feature">
      <div className="sectionhead">
        <div>
          <div className="eyebrow">Contract review</div>
          <h2>Voluntary exit rates</h2>
        </div>
        <span className="sm">
          {entries.length} contracts · {cutoff}% cutoff
        </span>
      </div>
      <label>
        Contract
        <select onChange={(e) => choose(+e.target.value)} value={selection}>
          {entries.map((r, i) => (
            <option key={i} value={i}>
              {r.Contract} · {r.Organization}
            </option>
          ))}
        </select>
      </label>
      <div className="tiers" style={{ marginTop: 14 }}>
        {["Forecast (%)", "Observed (%)", "Prior Rate (%)"].map((k, i) => (
          <div className="tier" key={k}>
            <span>{k.split(" (")[0]}</span>
            <span className="meter">
              <i
                style={{
                  background:
                    i === 1
                      ? "var(--good)"
                      : i === 2
                        ? "var(--weak)"
                        : "var(--primary)",
                  width: Math.min(100, Math.max(0, Number(row[k]))) + "%",
                }}
              />
              <em style={{ left: cutoff + "%" }} />
            </span>
            <strong>
              {fmt(row[k])}
              {row[k] != null && "%"}
            </strong>
          </div>
        ))}
      </div>
      <p className="hint">
        {row["Review Flag"]} · {row["Org Type"]} · The vertical marker is the
        review cutoff. These are aggregate rates for a contract and cannot
        predict an individual member’s choice.
      </p>
    </section>
  );
}
