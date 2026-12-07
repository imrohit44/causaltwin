import { CheckCircle2, FileText, Upload } from 'lucide-react';
import { LocalFactoryDataset } from './localFactoryDataset';

type Props = {
  dataset: LocalFactoryDataset | null;
  selectedFile: File | null;
  busy: boolean;
  error: string;
  onSelect: (file: File | null) => void;
  onLoadFactory: () => void;
};

const formatSize = (bytes: number) => bytes < 1024 * 1024
  ? `${(bytes / 1024).toFixed(1)} KB`
  : `${(bytes / (1024 * 1024)).toFixed(2)} MB`;

export default function LocalDatasetUpload({ dataset, selectedFile, busy, error, onSelect, onLoadFactory }: Props) {
  return <div className="local-upload-workspace">
    <section className="card local-upload-card">
      <div className="card-head"><div><span className="section-kicker">PRESENTATION INPUT</span><h2>Select a CSV file</h2></div><Upload size={17}/></div>
      <label className="primary upload-select"><Upload size={15}/>{busy ? 'Loading factory sample…' : 'Choose CSV file'}<input type="file" accept=".csv,text/csv" disabled={busy} onChange={event => { onSelect(event.target.files?.[0] ?? null); event.target.value = ''; }}/></label>
      {selectedFile && <div className="selected-file" role="status">
        <FileText size={16}/><div><b>{selectedFile.name}</b><span>{formatSize(selectedFile.size)} · {error ? 'Could not load local factory sample' : busy ? 'Loading factory sample' : 'Accepted for this presentation'}</span></div>
        {!error && <CheckCircle2 size={17} className="accepted-icon"/>}
      </div>}
      {error && <div className="error" role="alert">{error}<button type="button" onClick={onLoadFactory}>Retry</button></div>}
      {selectedFile && !error && <p className="local-upload-note">The local factory sample powers the investigation results.</p>}
    </section>

    {dataset ? <section className="card">
      <div className="card-head"><div><span className="section-kicker">ACTIVE INVESTIGATION DATA</span><h2>{dataset.dataset_label}</h2></div><span className="badge synthetic">LOCAL FACTORY SAMPLE</span></div>
      <div className="stats"><div className="stat"><span>OBSERVATIONS</span><b>{dataset.row_count.toLocaleString()}</b></div><div className="stat"><span>VARIABLES</span><b>{dataset.columns.length}</b></div><div className="stat"><span>SOURCE</span><b>Factory sample</b></div></div>
      <div className="table-wrap"><table><thead><tr><th>ROW</th>{dataset.columns.map(column => <th key={column}>{column}</th>)}</tr></thead><tbody>{dataset.preview.map((row, index) => <tr key={index}><td>{index}</td>{dataset.columns.map(column => <td key={column}>{typeof row[column] === 'number' ? row[column].toFixed(column === 'failure' ? 0 : 3) : '—'}</td>)}</tr>)}</tbody></table></div>
    </section> : <section className="card local-sample-empty"><h2>Factory sample</h2><p>Load the included factory sample to make it the active investigation dataset.</p><button type="button" className="outline" disabled={busy} onClick={onLoadFactory}>Load factory sample</button></section>}
  </div>;
}
