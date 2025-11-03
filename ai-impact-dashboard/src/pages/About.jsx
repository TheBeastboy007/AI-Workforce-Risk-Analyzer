import { Card, CardContent } from "../components/ui/card";

export default function About() {
  return (
    <div className="container">
      <div className="header hero">
        <div className="title">About This Project</div>
        <div className="subtitle">Predict and visualize AI's impact on jobs across industries</div>
      </div>
      <Card className="panel">
        <CardContent>
          <p>
            This dashboard combines sentence embeddings with class-weighted models to classify AI Impact Level
            as Low, Moderate, or High. It also surfaces recommendations to reduce risk and grow resilient skills.
          </p>
          <p style={{marginTop:10}}>
            Tech stack: FastAPI, scikit-learn, sentence-transformers, React, Recharts, Vite.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}




