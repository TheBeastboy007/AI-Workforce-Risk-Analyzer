import { useMemo, useState } from "react";
import { Card, CardContent } from "../components/ui/card";

export default function Explore() {
  const [q, setQ] = useState("");
  const [industry, setIndustry] = useState("all");
  const jobs = useMemo(() => [
    { title: "Data Analyst", industry: "tech", risk: "Moderate" },
    { title: "Accountant", industry: "finance", risk: "High" },
    { title: "Nurse", industry: "health", risk: "Low" },
  ], []);
  const filtered = jobs.filter(j => (
    (industry === "all" || j.industry === industry) &&
    (q === "" || j.title.toLowerCase().includes(q.toLowerCase()))
  ));

  return (
    <div className="container">
      <div className="header hero">
        <div className="title">Explore Jobs</div>
        <div className="subtitle">Search and filter by industry and view indicative risk</div>
      </div>

      <div className="grid">
        <Card className="panel">
          <CardContent>
            <div className="inputs" style={{marginTop:12}}>
              <div className="row">
                <label className="label">Search</label>
                <input className="input" placeholder="e.g. Analyst" value={q} onChange={e => setQ(e.target.value)} />
              </div>
              <div className="row">
                <label className="label">Industry</label>
                <select className="select" value={industry} onChange={e=> setIndustry(e.target.value)}>
                  <option value="all">All</option>
                  <option value="tech">Technology</option>
                  <option value="finance">Finance</option>
                  <option value="health">Healthcare</option>
                </select>
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="panel">
          <CardContent>
            <h2>Results</h2>
            <div className="inputs" style={{marginTop:8}}>
              {filtered.map((j, i) => (
                <div key={i} style={{display:'flex', justifyContent:'space-between', alignItems:'center', border:'1px solid var(--border)', borderRadius:10, padding:'10px 14px', background:'#fff'}}>
                  <div style={{color:'#0f172a'}}>{j.title}</div>
                  <div style={{display:'flex', gap:8, alignItems:'center'}}>
                    <span className="badge">{j.industry}</span>
                    <span className="badge">{j.risk}</span>
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );  
}




