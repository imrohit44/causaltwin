import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ClipboardList, Database, Factory, FlaskConical, LoaderCircle, Network, RefreshCw } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import GenericWorkspace from './GenericWorkspace';
import LandingPage from './LandingPage';
import PersistedInvestigationWorkspace from './PersistedInvestigationWorkspace';
import InvestigationScenarioWorkspace from './InvestigationScenarioWorkspace';
import SimulatorWorkflow from './SimulatorWorkflow';
import { INVESTIGATION_SCENARIO_MODEL as scenarioModel } from './investigationScenario';
import LocalDatasetUpload from './LocalDatasetUpload';
import { loadLocalFactoryDataset } from './localFactoryDataset';
import type { LocalFactoryDataset } from './localFactoryDataset';
type Dataset = LocalFactoryDataset & {regime_metadata?:{known_change_timestep:number}};
const pages=[['overview','Overview & Data',Factory],['monitoring','What the data shows',Activity],['investigation','Investigation',Network],['simulator','Test & verify',FlaskSalad],['generic','Generic datasets',Database],['workflow','Saved investigations',ClipboardList]] as const;
function FlaskSalad(props:any){return <FlaskConical {...props}/>;}
const fmt=(n:any,d=2)=>typeof n==='number'?n.toFixed(d):'—';
export default function App(){
 const [page,setPage]=useState('landing'),[dataset,setDataset]=useState<Dataset|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[control,setControl]=useState<string>(scenarioModel.controls.coolantSetpoint.apiVariable),[dose,setDose]=useState<number>(scenarioModel.controls.coolantSetpoint.maximum),[uploadFile,setUploadFile]=useState<File|null>(null),[uploadError,setUploadError]=useState('');
 const mountedRef=useRef(true),runningRef=useRef(false);
 const preview=dataset?.preview??[],chartRows=useMemo(()=>preview.map((r,i)=>({row:i,...r})),[preview]);
 useEffect(()=>{mountedRef.current=true;return()=>{mountedRef.current=false}},[]);


 const run=async(fn:()=>Promise<void>)=>{if(runningRef.current)return;runningRef.current=true;if(mountedRef.current){setBusy(true);setError('')}try{await fn()}catch(e){if(mountedRef.current)setError(e instanceof Error?e.message:'The local factory sample could not be loaded.')}finally{runningRef.current=false;if(mountedRef.current)setBusy(false)}};
 const load=()=>run(async()=>{const local=await loadLocalFactoryDataset();setDataset(local)});
 const acceptCsv=(file:File|null)=>{setUploadFile(file);setUploadError('');if(!file)return;if(!file.name.toLowerCase().endsWith('.csv')||file.size===0){setUploadError('Choose a non-empty CSV file.');return;}void run(async()=>{try{const local=await loadLocalFactoryDataset();setDataset(local);setPage('overview');}catch(error){setUploadError(error instanceof Error?error.message:'The local factory sample could not be loaded.');}})};


 if(page==='landing')return <LandingPage dataset={dataset} busy={busy} error={error} onLoadDemo={load} onExploreDemo={()=>{setPage('overview');void load()}} onOpenWorkspace={()=>setPage('overview')} onOpenInvestigation={()=>{setError('');setPage('investigation')}}/>;
 return <div className="shell"><aside className="sidebar"><button className="brand home-brand" onClick={()=>setPage('landing')} aria-label="Return to CausalTwin home"><Factory/><span>CAUSAL<span className="accent">TWIN</span><small>LOCAL CAUSAL INVESTIGATION</small></span></button><p className="side-label">WORKSPACE</p><nav>{pages.map(([id,label,Icon])=><button key={id} className={page===id?'active':''} onClick={()=>setPage(id)}><Icon size={16}/>{label}</button>)}</nav><div className="side-bottom"><div className="local">● LOCAL SESSION</div><div className="side-dataset"><b>ACTIVE DATASET</b>{dataset?<><span>{dataset.dataset_label}</span><small>{dataset.row_count.toLocaleString()} observations · local sample</small></>:<span>None loaded</span>}</div></div></aside><main className="main"><header><span>CAUSALTWIN / {(pages.find(p=>p[0]===page)?.[1]??'').toUpperCase()}</span><span className="connection">● LOCAL PRESENTATION</span></header><div className="content">{error&&<div className="error"><AlertTriangle size={16}/>{error}<button onClick={()=>setError('')}>Dismiss</button></div>}<div className="page-heading"><div><div className="eyebrow">LOCAL EVIDENCE WORKSPACE</div><h1>{pages.find(p=>p[0]===page)?.[1]}</h1><p>{page==='investigation'?'Explore a proposed factory model and recalculate scenario outcomes.':'Observed data, explicit causal assumptions, and model-based what-if analysis.'}</p></div>{page==='overview'&&<button className="primary" onClick={load} disabled={busy}>{busy?<LoaderCircle className="spin"/>:<RefreshCw/>}Load factory sample</button>}</div>
 {page==='generic'||page==='workflow'||page==='investigation'?null:page==='simulator'?<SimulatorWorkflow control={control} dose={dose} onControlChange={setControl} onDoseChange={setDose}/>:page==='overview'?<LocalDatasetUpload dataset={dataset} selectedFile={uploadFile} busy={busy} error={uploadError} onSelect={acceptCsv} onLoadFactory={load}/>:!dataset?<div className="card empty"><Factory size={28}/><b>No dataset loaded</b><span>Load the local factory sample or open Generic datasets to work with your own schema.</span><button className="primary" onClick={load} disabled={busy}>{busy?'Loading…':'Load factory sample'}</button><button className="outline" onClick={()=>setPage('generic')}><Database size={15}/>Open Generic datasets</button></div>:<>
 <div className="stats"><Stat label="DATASET" value={dataset.dataset_label}/><Stat label="OBSERVATIONS" value={dataset.row_count.toLocaleString()}/><Stat label="SOURCE" value="Local factory sample"/></div>
 {page==='monitoring'&&<><div className="card"><div className="card-head"><div><span className="section-kicker">OBSERVED TELEMETRY · FIRST {preview.length} ROWS</span><h2>Machine load, temperature and vibration</h2></div></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartRows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="row"/><YAxis/><Tooltip/><Line dataKey="machine_load" stroke="#227b78" dot={false}/><Line dataKey="temperature" stroke="#c57641" dot={false}/><Line dataKey="vibration" stroke="#65749b" dot={false}/></LineChart></ResponsiveContainer></div></div><div className="two-col"><div className="card"><h2>Data quality check</h2><p className="muted">This view has no live quality report. Dataset validation remains available in Generic datasets.</p></div><div className="card"><h2>Change in operating conditions</h2><p>No observational regime comparison is attached to this view.</p>{dataset.source==='builtin_demo'&&<div className="groundtruth"><b>SIMULATOR METADATA · KNOWN</b><span>Configured regime transition at row {dataset.regime_metadata?.known_change_timestep}.</span><small>This metadata does not establish a causal mechanism change.</small></div>}</div></div></>}

   </>}<div className="investigation-scenario-page" style={{display:page==='investigation'?'block':'none'}}><InvestigationScenarioWorkspace onOpenTest={()=>setPage('simulator')}/></div><div className="generic-page" style={{display:page==='generic'?'block':'none'}}><GenericWorkspace CausalGraph={CausalGraph}/></div><div className="persisted-page" style={{display:page==='workflow'?'block':'none'}}><PersistedInvestigationWorkspace/></div>
 </div><footer>CAUSALTWIN · LOCAL FIRST · MCP STDIO AVAILABLE</footer></main></div>;
}
function variableLabel(value:string){return value.replace(/_/g,' ').replace(/\b\w/g,(c:string)=>c.toUpperCase());}
function stageLabel(value:string){const names:Record<string,string>={telemetry:'Data loaded',data_quality:'Data quality',regime_assessment:'Operating-condition comparison',discovery_window:'Analysis window',discovery:'Possible cause-and-effect links',scm_construction:'Causal model',intervention_identification:'Can we determine the effect?',effect_estimation:'How large is the effect?',intervention_simulation:'Simulator test'};return names[value]??variableLabel(value);}
function statusLabel(value:string){const names:Record<string,string>={COMPLETED:'Completed',SKIPPED:'Not run',ABSTAINED:'Not enough evidence for a reliable answer',FAILED:'Failed',UNAVAILABLE:'Unavailable',INSUFFICIENT_DATA:'Not enough data',NOT_REQUESTED:'Not requested',PARTIAL:'Partially completed',ESTIMATED:'Estimate returned',IDENTIFIED:'Identifiable under graph assumptions',UNSUPPORTED:'Not supported by this graph',INSUFFICIENT_INFORMATION:'Not enough information'};return names[value]??value;}
export function CausalGraph({ variables, edges, backgroundKnowledge }: { variables: string[]; edges: any[]; backgroundKnowledge: boolean }) {
  const width = Math.max(900, variables.length * 90);
  const height = Math.max(460, variables.length * 60);
  const cx = width / 2;
  const cy = height / 2;
  const nodeHeight = 42;
  const radius = Math.min(width, height) * 0.4;
  const arrowId = `graph-arrow-${useId().replace(/:/g, '')}`;
  const nodes = variables.map((name, index) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * index / Math.max(variables.length, 1));
    const x = cx + radius * Math.cos(angle);
    const y = cy + radius * Math.sin(angle);
    const displayName = variableLabel(name);
    const nodeWidth = Math.min(210, Math.max(130, displayName.length * 7 + 24));
    return { name, displayName, x, y, width: nodeWidth };
  });
  const byName = new Map(nodes.map(node => [node.name, node]));
  const supported = edges.filter(edge => byName.has(edge.source) && byName.has(edge.target));
  const edgeState = (edge: any) => `${edge.source_endpoint}-${edge.target_endpoint}`;
  const directedCount = supported.filter(edge => ['TAIL-ARROW', 'ARROW-TAIL'].includes(edgeState(edge))).length;
  const undirectedCount = supported.filter(edge => edgeState(edge) === 'TAIL-TAIL').length;
  const bidirectedCount = supported.filter(edge => edgeState(edge) === 'ARROW-ARROW').length;
  const unresolvedCount = supported.filter(edge => edge.source_endpoint === 'CIRCLE' || edge.target_endpoint === 'CIRCLE').length;
  const otherCount = supported.length - directedCount - undirectedCount - bidirectedCount - unresolvedCount;
  const clipped = (a: any, b: any) => {
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const distance = Math.hypot(dx, dy);
    const ux = dx / distance;
    const uy = dy / distance;
    const scale = 1 / Math.max(Math.abs(dx) / (a.width / 2), Math.abs(dy) / (nodeHeight / 2));
    return {
      x1: a.x + dx * scale + ux * 7,
      y1: a.y + dy * scale + uy * 7,
      x2: b.x - dx * scale - ux * 8,
      y2: b.y - dy * scale - uy * 8,
    };
  };
  const endpointMark = (type: string, x: number, y: number, dx: number, dy: number, key: string) => {
    if (type === 'CIRCLE') return <circle key={key} cx={x} cy={y} r="5.5" className="endpoint-circle"/>;
    if (type === 'TAIL') {
      const length = 8;
      const nx = -dy / Math.hypot(dx, dy) * length;
      const ny = dx / Math.hypot(dx, dy) * length;
      return <line key={key} x1={x - nx} y1={y - ny} x2={x + nx} y2={y + ny} className="endpoint-tail"/>;
    }
    return null;
  };
  const relationshipLabel = (edge: any) => {
    if (edge.source_endpoint === 'TAIL' && edge.target_endpoint === 'ARROW') return `Directed graph mark: ${variableLabel(edge.source)} to ${variableLabel(edge.target)}`;
    if (edge.source_endpoint === 'ARROW' && edge.target_endpoint === 'TAIL') return `Directed graph mark: ${variableLabel(edge.target)} to ${variableLabel(edge.source)}`;
    if (edge.source_endpoint === 'TAIL' && edge.target_endpoint === 'TAIL') return 'Undirected relationship';
    if (edge.source_endpoint === 'ARROW' && edge.target_endpoint === 'ARROW') return 'Bidirected relationship';
    if (edge.source_endpoint === 'CIRCLE' || edge.target_endpoint === 'CIRCLE') return 'At least one endpoint remains unresolved';
    return 'Endpoint relationship';
  };

  return <div className="causal-graph-wrap">
    <div className="graph-scroll"><svg className="causal-graph" style={{ width: `${width}px`, maxWidth: 'none' }} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Discovered graph preserving directed, unresolved, undirected, and bidirected endpoint marks">
      <defs><marker id={arrowId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#33785f"/></marker></defs>
      {supported.map((edge: any, index: number) => {
        const source = byName.get(edge.source)!;
        const target = byName.get(edge.target)!;
        const points = clipped(source, target);
        const knownRule = backgroundKnowledge && (edge.background_knowledge_oriented === true || edge.orientation_source === 'background_knowledge');
        return <g key={index} className={knownRule ? 'knowledge-edge' : ''}>
          <line x1={points.x1} y1={points.y1} x2={points.x2} y2={points.y2} className="graph-line"
            markerStart={edge.source_endpoint === 'ARROW' ? `url(#${arrowId})` : undefined}
            markerEnd={edge.target_endpoint === 'ARROW' ? `url(#${arrowId})` : undefined}/>
          {endpointMark(edge.source_endpoint, points.x1, points.y1, points.x2 - points.x1, points.y2 - points.y1, 'source')}
          {endpointMark(edge.target_endpoint, points.x2, points.y2, points.x1 - points.x2, points.y1 - points.y2, 'target')}
        </g>;
      })}
      {nodes.map(node => <g key={node.name}>
        <rect x={node.x - node.width / 2} y={node.y - nodeHeight / 2} width={node.width} height={nodeHeight} rx="6" className="graph-node"/>
        <text x={node.x} y={node.y + 4} textAnchor="middle" className="graph-label">{node.displayName}</text>
      </g>)}
    </svg></div>
    <div className="graph-legend">
      <span title="One tail endpoint and one arrow endpoint">Directed: tail ? arrow</span>
      <span title="Tail endpoints at both ends">Undirected: tail ? tail</span>
      <span title="Circle endpoint means the direction at that end is unresolved">Unresolved: circle endpoint(s)</span>
      <span title="Arrow endpoints at both ends; this is not a directed edge">Bidirected: arrow ? arrow</span>
      {backgroundKnowledge && <span title="Discovery response says known constraints were enabled">Known system rules were enabled</span>}
    </div>
    <p className="graph-interpretation">{directedCount} directed, {undirectedCount} undirected, {unresolvedCount} with unresolved endpoints, and {bidirectedCount} bidirected relationships{otherCount ? `; ${otherCount} other endpoint combinations` : ''}. An unresolved endpoint does not establish which variable influences the other.{backgroundKnowledge ? ' The response reports known system rules were enabled; individual edge provenance is not supplied.' : ''}</p>
    <h3 className="fallback-title">Accessible relationship list</h3>
    {supported.length ? <ul className="graph-edge-list">{supported.map((edge: any, index: number) => <li key={index}>
      <span>{variableLabel(relationshipLabel(edge))}</span><code>{edge.notation ?? `${edge.source_endpoint}-${edge.target_endpoint}`}</code>
      {backgroundKnowledge && (edge.background_knowledge_oriented === true || edge.orientation_source === 'background_knowledge') && <span className="badge warn">Known-rule orientation</span>}
    </li>)}</ul> : <p className="muted">No edges were returned. The variables remain listed in the graph.</p>}
  </div>;
}
function Stat({label,value}:{label:string;value:any}){return <div className="stat"><span>{label}</span><b>{value}</b></div>}
