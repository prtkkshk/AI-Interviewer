import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar } from "recharts";

export function CompetencyPage() {
  const [role, setRole] = useState<"pm" | "ai_pm">("pm");
  
  const { data, isLoading } = useQuery({
    queryKey: ["competency", role],
    queryFn: () => api.getCompetency(role),
  });
  
  const { data: history } = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.getSessions(),
  });

  if (isLoading) {
    return (
      <div role="status" aria-live="polite" className="p-8 text-slate-500 text-center">
        Loading competency tracking...
      </div>
    );
  }

  const sessionCount = history?.items?.filter(s => s.evaluation_status === 'succeeded' && s.role === role).length || 0;
  
  const seriesZero = data?.series?.[0]?.data;
  const latestSessionId = (seriesZero && seriesZero.length > 0) ? seriesZero[seriesZero.length - 1].session_id : null;

  const radarData = data?.series?.map(s => {
    const latestData = s.data.find(d => d.session_id === latestSessionId);
    return {
      subject: s.competency,
      A: latestData ? latestData.score : 0,
      fullMark: 5,
    };
  }).filter(d => d.A > 0) || [];

  return (
    <div className="max-w-5xl mx-auto p-4 sm:p-8">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 mb-8">
        <h2 className="text-2xl font-bold text-slate-900">Competency Tracking</h2>
        <div role="tablist" aria-label="Select Target Role" className="flex bg-slate-200 p-1 rounded-lg">
          <button 
            type="button"
            role="tab"
            aria-selected={role === "pm"}
            className={`px-4 py-1.5 rounded-md text-sm transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
              role === "pm" ? "bg-white shadow-xs font-semibold text-slate-900" : "text-slate-600 hover:text-slate-900"
            }`}
            onClick={() => setRole("pm")}
          >
            Product Manager
          </button>
          <button 
            type="button"
            role="tab"
            aria-selected={role === "ai_pm"}
            className={`px-4 py-1.5 rounded-md text-sm transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
              role === "ai_pm" ? "bg-white shadow-xs font-semibold text-slate-900" : "text-slate-600 hover:text-slate-900"
            }`}
            onClick={() => setRole("ai_pm")}
          >
            AI Product Manager
          </button>
        </div>
      </div>

      {sessionCount < 3 ? (
        <div className="bg-yellow-50 border border-yellow-200 p-6 rounded-lg text-yellow-800 text-center mb-8">
          <h3 className="font-semibold mb-2">Not enough data to show a trend yet</h3>
          <p className="text-sm">Complete at least 3 {role === 'pm' ? 'PM' : 'AI PM'} sessions to view your longitudinal competency tracking and reliable trend lines.</p>
          <p className="text-sm mt-2 text-yellow-700">Currently completed: {sessionCount} / 3</p>
        </div>
      ) : (
        <div className="space-y-12">
          {radarData.length > 0 && (
            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
              <h3 className="font-semibold text-lg mb-6 text-center">Latest Profile Shape</h3>
              <div className="h-80 w-full max-w-lg mx-auto">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart cx="50%" cy="50%" outerRadius="80%" data={radarData}>
                    <PolarGrid />
                    <PolarAngleAxis dataKey="subject" tick={{ fill: '#4B5563', fontSize: 12 }} />
                    <PolarRadiusAxis angle={30} domain={[0, 5]} tick={{ fontSize: 10 }} />
                    <Radar name="Latest Session" dataKey="A" stroke="#3B82F6" fill="#3B82F6" fillOpacity={0.6} />
                    <Tooltip />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {data?.series?.map(s => (
              <div key={s.competency} className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
                <h3 className="font-semibold mb-4 capitalize">{s.competency}</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={s.data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB" />
                      <XAxis 
                        dataKey="date" 
                        tickFormatter={(val: any) => new Date(val).toLocaleDateString(undefined, {month: 'short', day: 'numeric'})}
                        tick={{fontSize: 12, fill: '#6B7280'}}
                        axisLine={false}
                        tickLine={false}
                      />
                      <YAxis domain={[0, 5]} ticks={[1,2,3,4,5]} tick={{fontSize: 12, fill: '#6B7280'}} axisLine={false} tickLine={false} />
                      <Tooltip 
                        labelFormatter={(l: any) => new Date(l).toLocaleString()}
                        contentStyle={{ borderRadius: '8px', border: 'none', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}
                      />
                      <Legend iconType="circle" />
                      <Line type="monotone" name="Raw Score" dataKey="score" stroke="#D1D5DB" strokeWidth={2} dot={{r: 4, fill: '#9CA3AF'}} activeDot={{r: 6}} />
                      <Line type="monotone" name="Trend (EWMA)" dataKey="ewma" stroke="#3B82F6" strokeWidth={3} dot={false} activeDot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
