export function Progress({ answered, target }: { answered: number; target: number }) {
  const pct = Math.min(100, Math.round((answered / target) * 100));
  return (
    <div className="w-full">
      <div className="mb-1 flex justify-between text-xs font-medium text-slate-500">
        <span>
          Question {Math.min(answered + 1, target)} of {target}
        </span>
        <span>{pct}%</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
        <div
          className="h-full rounded-full bg-indigo-600 transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}
