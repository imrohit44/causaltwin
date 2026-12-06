import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ClipboardList, Database, Factory, FlaskConical, LoaderCircle, Network, RefreshCw, ShieldCheck, Upload } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import GenericWorkspace from './GenericWorkspace';
import LandingPage from './LandingPage';
import PersistedInvestigationWorkspace from './PersistedInvestigationWorkspace';
import InvestigationScenarioWorkspace from './InvestigationScenarioWorkspace';
type Dataset = {dataset_id:string;row_count:number;columns:string[];preview:Record<string,number>[];seed?:number;source:'builtin_demo'|'user_uploaded';filename?:string;dataset_fingerprint:string;regime_metadata?:{known_change_timestep:number};mapping_metadata?:{source_to_canonical_mapping:Record<string,string>;unmapped_source_columns:string[];synthetic_columns:string[];synthetic_setpoint_method?:string|null};warnings?:string[]};
const telemetryVariables=['machine_load_setpoint','machine_load','coolant_setpoint','coolant_flow','temperature','vibration','pressure','failure'];
class ApiRequestError extends Error{constructor(readonly status:number,readonly payload:any){super(`Request failed with HTTP ${status}.`);this.name='ApiRequestError';}}
function userMessage(error:unknown){if(error instanceof ApiRequestError){const detail=error.payload?.detail??error.payload;if(typeof detail==='string'){const message=detail.trim();if(message.startsWith('<')||message.startsWith('{')||message.startsWith('[')||message.includes('Traceback (most recent call last)'))return `The CausalTwin API returned an error (HTTP ${error.status}).`;return message.startsWith('"')&&message.endsWith('"')?message.slice(1,-1):message;}if(detail?.message)return detail.message;if(Array.isArray(detail))return detail.map((item:any)=>{const location=Array.isArray(item.loc)?item.loc.filter((part:any)=>part!=='body').map(variableLabel).join(' > '):'',message=item.msg??'Invalid value';return location?`${location}: ${message}`:message}).join('; ');if(detail?.issues?.length)return detail.issues.map((i:any)=>`${variableLabel(i.column)}: ${(i.code??'invalid value').replace(/_/g,' ')}${typeof i.count==='number'?` (${i.count})`:''}`).join('; ');if(detail?.missing_variables?.length)return `This file is missing columns needed for analysis: ${detail.missing_variables.map(variableLabel).join(', ')}.`;return `The CausalTwin API returned an error (HTTP ${error.status}).`;}if(error instanceof TypeError)return 'Could not reach the CausalTwin API. Check your connection and try again.';return String(error).replace(/^Error:\s*/,'');}
const pages=[['overview','Overview & Data',Factory],['monitoring','What the data shows',Activity],['investigation','Investigation',Network],['simulator','Test a change',FlaskSalad],['generic','Generic datasets',Database],['workflow','Saved investigations',ClipboardList]] as const;
const request=async(url:string,init?:RequestInit)=>{const isForm=init?.body instanceof FormData;const headers=isForm?init?.headers:{'Content-Type':'application/json',...init?.headers};const r=await fetch(url,{...init,headers});const raw=await r.text();let body:any=null;try{body=raw?JSON.parse(raw):null}catch{body=raw}if(!r.ok)throw new ApiRequestError(r.status,body);return body;};
function FlaskSalad(props:any){return <FlaskConical {...props}/>;}
const fmt=(n:any,d=2)=>typeof n==='number'?n.toFixed(d):'—';
export default function App(){
 const [page,setPage]=useState('landing'),[dataset,setDataset]=useState<Dataset|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[control,setControl]=useState('coolant_setpoint'),[dose,setDose]=useState(35),[simulations,setSimulations]=useState<any[]>([]),[uploadFile,setUploadFile]=useState<File|null>(null),[uploadPreview,setUploadPreview]=useState<any|null>(null),[columnMapping,setColumnMapping]=useState<Record<string,string>>({}),[syntheticSetpointEnabled,setSyntheticSetpointEnabled]=useState(false),[uploadError,setUploadError]=useState(''),[uploadSuccess,setUploadSuccess]=useState('');
 const mountedRef=useRef(true),runningRef=useRef(false);
 const preview=dataset?.preview??[],chartRows=useMemo(()=>preview.map((r,i)=>({row:i,...r})),[preview]);
 const isFactoryV2Sample=uploadFile?.name.toLowerCase()==='causaltwin_industrial_dataset_v2.csv'&&Array.isArray(uploadPreview?.columns)&&['time_step','machine_load','ambient_temperature','coolant_setpoint','coolant_flow','temperature','vibration','pressure','failure','regime'].every((name:string)=>uploadPreview.columns.includes(name))&&uploadPreview.columns.length===10;
 const missingUploadVariables=telemetryVariables.filter(variable=>!Object.values(columnMapping).includes(variable)&&!(variable==='machine_load_setpoint'&&syntheticSetpointEnabled&&isFactoryV2Sample));
 const mappingReady=missingUploadVariables.length===0&&new Set(Object.values(columnMapping)).size===Object.values(columnMapping).length;
 useEffect(()=>{mountedRef.current=true;return()=>{mountedRef.current=false}},[]);


 const run=async(fn:()=>Promise<void>)=>{if(runningRef.current)return;runningRef.current=true;if(mountedRef.current){setBusy(true);setError('')}try{await fn()}catch(e){if(mountedRef.current)setError(userMessage(e))}finally{runningRef.current=false;if(mountedRef.current)setBusy(false)}};
 const load=()=>run(async()=>{const d=await request('/api/demo/dataset');setDataset({...d,source:'builtin_demo'});setSimulations([]);setUploadSuccess('')});
 const previewUpload=async(file:File|null)=>{setUploadFile(file);setUploadPreview(null);setColumnMapping({});setSyntheticSetpointEnabled(false);setUploadError('');setUploadSuccess('');if(!file)return;const form=new FormData();form.append('file',file);try{const result=await request('/api/data/preview',{method:'POST',body:form});setUploadPreview(result);setColumnMapping(Object.fromEntries(result.columns.filter((c:string)=>telemetryVariables.includes(c)).map((c:string)=>[c,c])))}catch(e){setUploadError(userMessage(e))}};
 const confirmUpload=()=>uploadFile&&uploadPreview&&mappingReady&&run(async()=>{const form=new FormData();form.append('file',uploadFile);form.append('mapping_json',JSON.stringify({mapping:columnMapping,synthetic_machine_load_setpoint:syntheticSetpointEnabled}));try{const d=await request('/api/data/upload',{method:'POST',body:form});setDataset(d);setSimulations([]);setUploadSuccess(`Loaded ${d.filename} as the active user-uploaded dataset.`);setUploadError('');setPage('overview')}catch(e){setUploadError(userMessage(e))}});

 const simulate=(v=dose,c=control)=>dataset&&run(async()=>{const x=await request('/api/interventions/simulate',{method:'POST',body:JSON.stringify({dataset_id:dataset.dataset_id,control_variable:c,intervention_value:v})});setSimulations(old=>[...old.filter(i=>i.control_variable!==c),x])});


 if(page==='landing')return <LandingPage dataset={dataset} busy={busy} error={error} onLoadDemo={load} onExploreDemo={()=>{setPage('overview');void load()}} onOpenWorkspace={()=>setPage('overview')}/>;
 return <div className="shell"><aside className="sidebar"><button className="brand home-brand" onClick={()=>setPage('landing')} aria-label="Return to CausalTwin home"><Factory/><span>CAUSAL<span className="accent">TWIN</span><small>LOCAL CAUSAL INVESTIGATION</small></span></button><p className="side-label">WORKSPACE</p><nav>{pages.map(([id,label,Icon])=><button key={id} className={page===id?'active':''} onClick={()=>setPage(id)}><Icon size={16}/>{label}</button>)}</nav><div className="side-bottom"><div className="local">● LOCAL SESSION</div><div className="side-dataset"><b>ACTIVE DATASET</b>{dataset?<><span>{dataset.dataset_id}</span><small>{dataset.row_count.toLocaleString()} observations ? {dataset.source==='builtin_demo'?'Built-in synthetic demo':'User-uploaded dataset'}</small></>:<span>None loaded</span>}</div></div></aside><main className="main"><header><span>CAUSALTWIN / {(pages.find(p=>p[0]===page)?.[1]??'').toUpperCase()}</span><span className="connection">● API READY {dataset&&` · ${dataset.dataset_id}`}</span></header><div className="content">{error&&<div className="error"><AlertTriangle size={16}/>{error}<button onClick={()=>setError('')}>Dismiss</button></div>}<div className="page-heading"><div><div className="eyebrow">LOCAL EVIDENCE WORKSPACE</div><h1>{pages.find(p=>p[0]===page)?.[1]}</h1><p>{page==='investigation'?'Explore a proposed factory model and recalculate scenario outcomes.':'Observed data, explicit causal assumptions, and model-based what-if analysis.'}</p></div>{page==='overview'&&<button className="primary" onClick={load} disabled={busy}>{busy?<LoaderCircle className="spin"/>:<RefreshCw/>}Load Factory Demo</button>}</div>
 {page==='generic'||page==='workflow'||page==='investigation'?null:!dataset?<div className="card empty"><Factory size={28}/><b>No dataset loaded</b><span>Load the built-in demo or open Generic datasets to upload a dataset with its own schema.</span><button className="primary" onClick={load} disabled={busy}>{busy?'Loading…':'Load Factory Demo'}</button><button className="outline" onClick={()=>setPage('generic')}><Database size={15}/>Open Generic datasets</button><label className="primary upload-select"><Upload size={15}/>Upload factory-format dataset<input type="file" accept=".csv,text/csv" onChange={e=>previewUpload(e.target.files?.[0]??null)}/></label></div>:<>
 <div className="stats"><Stat label="DATASET ID" value={dataset.dataset_id}/><Stat label="OBSERVATIONS" value={dataset.row_count.toLocaleString()}/><Stat label="SOURCE" value={dataset.source==='builtin_demo'?'Built-in demo':'User upload'}/><Stat label={dataset.source==='builtin_demo'?'SEED':'FILE'} value={dataset.seed??dataset.filename??'?'}/></div>
 {page==='overview'&&<><div className="card upload-actions"><button className="outline" onClick={load} disabled={busy}><RefreshCw size={14}/>Load Factory Demo</button><label className="primary upload-select"><Upload size={15}/>Upload your dataset<input type="file" accept=".csv,text/csv" onChange={e=>previewUpload(e.target.files?.[0]??null)}/></label>{uploadFile&&<span className="muted">Selected: {uploadFile.name} ({(uploadFile.size/1024).toFixed(1)} KB)</span>}{uploadSuccess&&<span className="upload-success"><ShieldCheck size={14}/>{uploadSuccess}</span>}</div>{uploadError&&<div className="error"><AlertTriangle size={16}/>{uploadError}</div>}{uploadPreview&&uploadFile&&<div className="card"><div className="card-head"><div><span className="section-kicker">LOCAL CSV ? {uploadFile.name} ? {(uploadPreview.file_size_bytes/1024).toFixed(1)} KB ? {uploadPreview.row_count.toLocaleString()} rows</span><h2>Review columns and map telemetry</h2></div></div><p className="muted">The factory workflow needs eight canonical variables. Matching headers are preselected by exact name; other columns stay unmapped until you choose them. Extra columns are retained as unmapped source data and are not treated as measurements.</p><div className="mapping-grid">{telemetryVariables.map(variable=>{const selectedSource=Object.entries(columnMapping).find(([,target])=>target===variable)?.[0]??'';const absent=selectedSource===''&&!(variable==='machine_load_setpoint'&&syntheticSetpointEnabled&&isFactoryV2Sample);return <label key={variable}>{variableLabel(variable)}{absent&&<small className="mapping-missing">Missing required source</small>}<select value={selectedSource} onChange={e=>{const next={...columnMapping};for(const [source,target] of Object.entries(next))if(target===variable)delete next[source];if(e.target.value)next[e.target.value]=variable;setColumnMapping(next)}}><option value="">Select source column</option>{uploadPreview.columns.map((col:string)=><option key={col} value={col} disabled={Boolean(columnMapping[col]&&columnMapping[col]!==variable)}>{col}{columnMapping[col]&&columnMapping[col]!==variable?' ? already assigned':''}</option>)}</select><small>CSV source &rarr; {variableLabel(variable)}. No unrelated source is selected automatically.</small>{variable==='machine_load_setpoint'&&isFactoryV2Sample&&<span className="synthetic-setpoint-option"><input type="checkbox" checked={syntheticSetpointEnabled} onChange={e=>setSyntheticSetpointEnabled(e.target.checked)}/><span><b>Use a simulated setpoint for this synthetic sample</b><small>Derived deterministically from machine load with bounded variation. This is not a measured CSV column.</small></span></span>}</label>})}</div><div className="mapping-review"><b>Mapping preview</b><ul>{Object.entries(columnMapping).map(([source,target])=><li key={source}><code>{source}</code><span aria-hidden="true">&rarr;</span><b>{variableLabel(target)}</b></li>)}{syntheticSetpointEnabled&&<li><code>derived from machine_load</code><span aria-hidden="true">&rarr;</span><b>Machine Load Setpoint <small>(simulated)</small></b></li>}</ul><p><b>Unmapped source columns:</b> {uploadPreview.columns.filter((source:string)=>!Object.prototype.hasOwnProperty.call(columnMapping,source)).join(', ')||'None'}. They are not passed as factory measurements.</p></div><div className="table-wrap"><table><thead><tr>{uploadPreview.columns.map((col:string)=><th key={col}>{col}</th>)}</tr></thead><tbody>{uploadPreview.preview.slice(0,6).map((row:Record<string,unknown>,i:number)=><tr key={i}>{uploadPreview.columns.map((col:string)=><td key={col}>{String(row[col]??'')}</td>)}</tr>)}</tbody></table></div><button className="primary" onClick={confirmUpload} disabled={busy||!mappingReady}>{busy?'Validating and loading?':'Confirm reviewed mappings and use dataset'}</button></div>}{<div className="card"><div className="card-head"><div><span className="section-kicker">{dataset.source==='builtin_demo'?'BUILT-IN SYNTHETIC TELEMETRY':'USER-UPLOADED TELEMETRY'}</span><h2>{dataset.filename??'Dataset preview'}</h2></div><span className="badge synthetic">{dataset.source==='builtin_demo'?'BUILT-IN SYNTHETIC DEMO':'USER-UPLOADED DATA'}</span></div><p className="muted">Fingerprint: {dataset.dataset_fingerprint}</p><div className="table-wrap"><table><thead><tr><th>ROW</th>{dataset.columns.map(c=><th key={c}>{variableLabel(c)}{dataset.mapping_metadata?.synthetic_columns?.includes(c)&&<small className="synthetic-label"> ? SIMULATED</small>}</th>)}</tr></thead><tbody>{preview.slice(0,12).map((r,i)=><tr key={i}><td>{i}</td>{dataset.columns.map(c=><td key={c}>{fmt(r[c],c==='failure'?0:2)}</td>)}</tr>)}</tbody></table></div><p className="source-note"><ShieldCheck size={14}/>{dataset.source==='builtin_demo'?'Observable columns only; hidden simulator state is excluded.':'Uploaded observations mapped to the canonical telemetry schema; no simulator ground truth was added.'}</p>{Boolean(dataset.mapping_metadata?.synthetic_columns?.length)&&<div className="mapping-warning"><b>Simulated input, not measured telemetry</b><p>{dataset.mapping_metadata?.synthetic_setpoint_method}. Interpret analyses involving this variable as using a derived synthetic value.</p></div>}{Boolean(dataset.mapping_metadata?.unmapped_source_columns?.length)&&<p className="muted">Preserved separately as unmapped source columns: {dataset.mapping_metadata?.unmapped_source_columns?.join(', ')}.</p>}</div>}</>}
 {page==='monitoring'&&<><div className="card"><div className="card-head"><div><span className="section-kicker">OBSERVED TELEMETRY · FIRST {preview.length} ROWS</span><h2>Machine load, temperature and vibration</h2></div></div><div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartRows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="row"/><YAxis/><Tooltip/><Line dataKey="machine_load" stroke="#227b78" dot={false}/><Line dataKey="temperature" stroke="#c57641" dot={false}/><Line dataKey="vibration" stroke="#65749b" dot={false}/></LineChart></ResponsiveContainer></div></div><div className="two-col"><div className="card"><h2>Data quality check</h2><p className="muted">This view has no live quality report. Dataset validation remains available in Generic datasets.</p></div><div className="card"><h2>Change in operating conditions</h2><p>No observational regime comparison is attached to this view.</p>{dataset.source==='builtin_demo'&&<div className="groundtruth"><b>SIMULATOR METADATA · KNOWN</b><span>Configured regime transition at row {dataset.regime_metadata?.known_change_timestep}.</span><small>This metadata does not establish a causal mechanism change.</small></div>}</div></div></>}

 {page==='simulator'&&(dataset.source==='builtin_demo'?<><div className="source-strip">Simulator source: Built-in synthetic demo</div><div className="card controls"><h2>Paired simulator experiment</h2><div className="form-grid"><label>CONTROL TO TEST<select value={control} onChange={e=>{setControl(e.target.value);setDose(e.target.value==='coolant_setpoint'?35:.3)}}><option value="machine_load_setpoint">Machine load setpoint</option><option value="coolant_setpoint">Coolant setpoint</option></select></label><label>TEST VALUE<input type="number" value={dose} onChange={e=>setDose(Number(e.target.value))}/></label><button className="primary" disabled={busy} onClick={()=>simulate()}>Run simulation</button><button className="outline" disabled={busy} onClick={()=>simulate(control==='coolant_setpoint'?.3:35,control==='coolant_setpoint'?'machine_load_setpoint':'coolant_setpoint')}>Run other control</button></div></div>{simulations.map((s:any)=><div className="card" key={s.control_variable}><span className="badge synthetic">SIMULATOR-MEASURED RESULTS</span><h2>{s.control_variable} set to {s.intervention_value}</h2><p className="muted">Baseline versus intervention ? seed {s.seed} ? {s.n_observations.toLocaleString()} observations</p><div className="metric-comparisons">{[
 ['Failure rate','failure_rate','failure_rate','%'],['Temperature','mean_temperature','mean_temperature','\u00b0C'],['Vibration','mean_vibration','mean_vibration','mm/s'],['Pressure','mean_pressure','mean_pressure','bar'],['Machine load','mean_machine_load','mean_machine_load','']
 ].map(([label,key,deltaKey,unit]:any)=><MetricComparison key={key} label={label} baseline={s.baseline_metrics[key]} intervention={s.intervention_metrics[key]} delta={s.metric_deltas[deltaKey]?.absolute_change} unit={unit} percent={key==='failure_rate'}/>)}</div><div className="comparison-note"><b>Read the metrics separately.</b> A temperature change does not imply a failure-rate change.</div><details><summary>Simulator reproducibility details</summary><pre className="json">{JSON.stringify({simulation_id:s.simulation_id,scenario_id:s.scenario_id,control_variable:s.control_variable,baseline_control_value:s.baseline_control_value,intervention_value:s.intervention_value,comparison_method:s.comparison_method,limitations:s.limitations},null,2)}</pre></details></div>)}</>:<div className="card"><h2>Simulator comparison unavailable for uploaded data</h2><p className="muted">These observations are user-uploaded; the local factory simulator cannot replay interventions against them. The separate observational investigation remains available.</p></div>)}
  </>}<div className="investigation-scenario-page" style={{display:page==='investigation'?'block':'none'}}><InvestigationScenarioWorkspace/></div><div className="generic-page" style={{display:page==='generic'?'block':'none'}}><GenericWorkspace CausalGraph={CausalGraph}/></div><div className="persisted-page" style={{display:page==='workflow'?'block':'none'}}><PersistedInvestigationWorkspace/></div>
 </div><footer>CAUSALTWIN · LOCAL FIRST · MCP STDIO AVAILABLE</footer></main></div>;
}
function MetricComparison({label,baseline,intervention,delta,unit,percent}:{label:string;baseline:number;intervention:number;delta:number;unit:string;percent:boolean}){
 const scale=percent?100:1, show=(v:number)=>`${(v*scale).toFixed(2)}${unit?` ${unit}`:''}`;
 const change=percent?`${(delta*100).toFixed(2)} percentage points`:`${delta>0?'+':''}${delta.toFixed(2)}${unit?` ${unit}`:''}`;
 return <article className="metric-comparison"><b>{label}</b><div><span>Baseline</span><strong>{show(baseline)}</strong></div><div><span>Intervention</span><strong>{show(intervention)}</strong></div><div className="metric-delta"><span>Absolute difference</span><strong>{change}</strong></div></article>;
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
