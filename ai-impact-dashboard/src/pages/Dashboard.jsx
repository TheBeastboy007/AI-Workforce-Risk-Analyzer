import { useMemo, useState } from "react";
import { predictImpact } from "../api";
import { Card, CardContent } from "../components/ui/card";
import { ResponsiveContainer, PieChart, Pie, Cell, Tooltip } from "recharts";

export default function Dashboard() {
  const [jobTitle, setJobTitle] = useState("");
  const [skills, setSkills] = useState("");
  const [education, setEducation] = useState("");
  const [result, setResult] = useState(null);
  const [proba, setProba] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);

  const demoKpis = useMemo(() => ([
    { label: "Jobs Analyzed", value: "26,715" },
    { label: "Avg. Risk", value: "Moderate" },
    { label: "Skills in Vocabulary", value: "3,214" },
  ]), []);

  const handlePredict = async () => {
    setLoading(true);
    try {
      const data = await predictImpact({ job_title: jobTitle, skills, education });
      const impact = data.impact_level || data.result || data.prediction || null;
      setResult(impact);
      setProba(data.probabilities || null);
      setHistory(h => [{ when: new Date().toLocaleTimeString(), jobTitle, impact }, ...h].slice(0, 6));
    } finally {
      setLoading(false);
    }
  };

  // Lightweight option sets for dropdowns (can be wired to API later)
  const jobTitleOptions = [
    "Data Analyst", "Software Engineer", "Product Manager", "Business Analyst", "Marketing Specialist",
    "Accountant", "HR Manager", "Operations Manager", "Customer Support", "Data Scientist"
  ];
  const skillOptions = [
    "Python", "SQL", "Excel", "Tableau", "Power BI", "Communication", "Project Management", "Machine Learning",
    "Statistics", "Stakeholder Management", "Data Visualization", "Leadership"
  ];
  const educationOptions = [
    "High School", "Associate Degree", "Bachelor’s Degree", "Master’s Degree", "PhD"
  ];

  const appendSkill = (s) => {
    const cur = skills.trim();
    if (!cur) { setSkills(s); return; }
    const items = cur.split(',').map(x=>x.trim()).filter(Boolean);
    if (!items.includes(s)) {
      items.push(s);
      setSkills(items.join(', '));
    }
  };

  return (
    <div className="container">
      <div className="header hero">
        <div>
          <div className="title">🤖 AI Job Impact Risk Dashboard</div>
          <div className="subtitle">Deep dive into risk, trends, and upskilling opportunities</div>
        </div>
        <div className="badge"><span className="dot"></span>Live</div>
      </div>

      <div className="grid grid-3">
        <Card className="panel">
          <CardContent>
            <h2>Candidate Profile</h2>
            <p>Enter your job context to estimate AI impact and get suggestions</p>
            <div className="inputs" style={{marginTop:12}}>
              <div className="row">
                <label className="label">Job Title</label>
                <input className="input" placeholder="e.g. Data Analyst" value={jobTitle} list="job-title-list" onChange={e => setJobTitle(e.target.value)} />
                <datalist id="job-title-list">
                  {jobTitleOptions.map(o => <option key={o} value={o} />)}
                </datalist>
              </div>
              <div className="row">
                <label className="label">Skills (comma separated)</label>
                <input className="input" placeholder="python, sql, tableau" value={skills} list="skills-list" onChange={e => setSkills(e.target.value)} />
                <datalist id="skills-list">
                  {skillOptions.map(o => <option key={o} value={o} />)}
                </datalist>
                <div style={{display:'flex', gap:8, flexWrap:'wrap', marginTop:6}}>
                  {skillOptions.slice(0,6).map(s => (
                    <button key={s} type="button" className="button secondary" onClick={()=>appendSkill(s)}>{s}</button>
                  ))}
                </div>
              </div>
              <div className="row row-2">
                <div>
                  <label className="label">Education</label>
                  <input className="input" placeholder="e.g. BSc Computer Science" value={education} list="education-list" onChange={e => setEducation(e.target.value)} />
                  <datalist id="education-list">
                    {educationOptions.map(o => <option key={o} value={o} />)}
                  </datalist>
                </div>
                <div>
                  <label className="label">Industry</label>
                  <select className="select" defaultValue="tech">
                    <option value="tech">Technology</option>
                    <option value="finance">Finance</option>
                    <option value="health">Healthcare</option>
                    <option value="manufacturing">Manufacturing</option>
                  </select>
                </div>
              </div>
              <div className="actions">
                <button className="button" onClick={handlePredict} disabled={loading}>{loading ? "Predicting…" : "Predict Impact"}</button>
                <button className="button secondary" onClick={() => { setJobTitle(""); setSkills(""); setEducation(""); setResult(null); setProba(null); }}>Reset</button>
              </div>
            </div>
            <div className="kpis">
              {demoKpis.map(k => (
                <div key={k.label} className="kpi">
                  <div className="hint">{k.label}</div>
                  <div className="value">{k.value}</div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card className="panel">
          <CardContent>
            <h2>Impact Result</h2>
            {!result && <p>Run a prediction to view risk level and suggestions.</p>}
            {result && (
              <div className="result-box">
                <div>
                  <div className="label">Predicted AI Impact Risk</div>
                  <div className="value" style={{fontSize:28, fontWeight:700, color:'var(--primary-strong)'}}>{result}</div>
                </div>
                {proba && (
                  <div>
                    <div className="label">Class probabilities</div>
                    <div style={{height:180}}>
                      <ResponsiveContainer>
                        <PieChart>
                          <Pie dataKey="value" data={Object.entries(proba).map(([k,v])=>({name:k, value: Math.round(v*100)}))} innerRadius={50} outerRadius={70} label>
                            {['#60a5fa','#fbbf24','#f87171'].map((c,i)=> <Cell key={i} fill={c} />)}
                          </Pie>
                          <Tooltip />
                        </PieChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
                <div>
                  <div className="label">Suggested Focus Skills</div>
                  <div style={{display:'flex', gap:8, flexWrap:'wrap'}}>
                    {['Reasoning', 'Data Literacy', 'Stakeholder Communication', 'AI Tools'].map(s => (
                      <span key={s} className="badge">{s}</span>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="panel">
          <CardContent>
            <h2>Recent Predictions</h2>
            {history.length === 0 && <p>No recent predictions yet.</p>}
            {history.length > 0 && (
              <div className="inputs" style={{marginTop:8}}>
                {history.map((h, i) => (
                  <div key={i} style={{display:'flex', justifyContent:'space-between', alignItems:'center', border:'1px solid var(--border)', borderRadius:10, padding:'8px 12px', background:'#fff'}}>
                    <div style={{color:'#0f172a'}}>{h.jobTitle || 'Untitled'}</div>
                    <div style={{display:'flex', gap:8, alignItems:'center'}}>
                      <span className="badge">{h.impact}</span>
                      <span className="label" style={{color:'var(--muted)'}}>{h.when}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}




