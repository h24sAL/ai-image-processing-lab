import type { Algorithm } from "../types";

interface Props {
  algorithm: Algorithm | undefined;
  values: Record<string, unknown>;
  onChange: (name: string, value: unknown) => void;
}

export function ParameterForm({ algorithm, values, onChange }: Props) {
  if (!algorithm) {
    return <p className="muted">アルゴリズムが見つかりません。</p>;
  }
  if (algorithm.parameters.length === 0) {
    return <p className="muted">この処理に調整パラメータはありません。</p>;
  }

  return (
    <div className="params">
      {algorithm.parameters.map((param) => {
        const value = values[param.name] ?? param.default;
        if (param.type === "select" && param.options) {
          return (
            <label key={param.name} className="field">
              <span>{param.label}</span>
              <select
                value={String(value)}
                onChange={(e) => {
                  const raw = e.target.value;
                  const matched = param.options?.find((opt) => String(opt) === raw);
                  onChange(param.name, matched ?? raw);
                }}
              >
                {param.options.map((opt) => (
                  <option key={String(opt)} value={String(opt)}>
                    {String(opt)}
                  </option>
                ))}
              </select>
            </label>
          );
        }

        if (param.type === "bool") {
          return (
            <label key={param.name} className="field field--check">
              <input
                type="checkbox"
                checked={Boolean(value)}
                onChange={(e) => onChange(param.name, e.target.checked)}
              />
              <span>{param.label}</span>
            </label>
          );
        }

        return (
          <label key={param.name} className="field">
            <span>{param.label}</span>
            <input
              type="number"
              value={Number(value)}
              min={param.min ?? undefined}
              max={param.max ?? undefined}
              step={param.step ?? (param.type === "int" ? 1 : 0.1)}
              onChange={(e) => {
                const next =
                  param.type === "int"
                    ? Number.parseInt(e.target.value, 10)
                    : Number.parseFloat(e.target.value);
                onChange(param.name, next);
              }}
            />
          </label>
        );
      })}
    </div>
  );
}
