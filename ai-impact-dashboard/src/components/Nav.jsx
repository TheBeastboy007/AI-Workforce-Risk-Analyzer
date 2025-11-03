import { NavLink } from "react-router-dom";

export default function Nav() {
  return (
    <div className="nav">
      <div className="nav-left">
        <div className="brand">AI Impact</div>
        <div className="links">
          <NavLink to="/" end className={({isActive})=> isActive? 'link active':'link'}>Dashboard</NavLink>
          <NavLink to="/explore" className={({isActive})=> isActive? 'link active':'link'}>Explore</NavLink>
          <NavLink to="/insights" className={({isActive})=> isActive? 'link active':'link'}>Insights</NavLink>
          <NavLink to="/about" className={({isActive})=> isActive? 'link active':'link'}>About</NavLink>
        </div>
      </div>
    </div>
  );
}




