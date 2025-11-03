import { Card, CardContent } from "../components/ui/card";

export default function Insights() {
  const items = [
    { title: "High-risk automation tasks", body: "Routine data entry, basic reporting, and template generation are most exposed." },
    { title: "Resilient skills", body: "Analytical reasoning, stakeholder communication, domain depth, and ethical judgment." },
    { title: "Upskilling roadmap", body: "Adopt AI tools, automate repetitive work, deepen domain knowledge, and lead initiatives." },
  ];
  return (
    <div className="container">
      <div className="header hero">
        <div className="title">Insights & Recommendations</div>
        <div className="subtitle">Actionable guidance to reduce AI risk and grow your career</div>
      </div>
      <div className="grid">
        {items.map((x, i) => (
          <Card key={i} className="panel">
            <CardContent>
              <h2>{x.title}</h2>
              <p style={{marginTop:8}}>{x.body}</p>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}




