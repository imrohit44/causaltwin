export type LocalFactoryDataset = {
  dataset_label: string;
  row_count: number;
  columns: string[];
  preview: Record<string, number>[];
  source: 'builtin_demo';
  filename: string;
};

const requiredColumns = [
  'machine_load_setpoint',
  'machine_load',
  'coolant_setpoint',
  'coolant_flow',
  'temperature',
  'vibration',
  'pressure',
  'failure',
];

let cachedDataset: LocalFactoryDataset | undefined;

export async function loadLocalFactoryDataset(): Promise<LocalFactoryDataset> {
  if (cachedDataset) return cachedDataset;
  const response = await fetch(`${import.meta.env.BASE_URL}data/factory-sample.csv`, { cache: 'force-cache' });
  if (!response.ok) throw new Error('The local factory sample could not be loaded. Refresh and try again.');
  const contents = await response.text();
  const lines = contents.trim().split(/\r?\n/);
  const columns = lines.shift()?.split(',').map(value => value.trim()) ?? [];
  if (columns.length !== requiredColumns.length || requiredColumns.some(column => !columns.includes(column))) {
    throw new Error('The local factory sample has an unexpected column layout.');
  }
  const rows = lines.filter(Boolean).map((line, rowIndex) => {
    const values = line.split(',');
    if (values.length !== columns.length) throw new Error(`The local factory sample has an invalid row at ${rowIndex + 2}.`);
    return Object.fromEntries(columns.map((column, index) => {
      const value = Number(values[index]);
      if (!Number.isFinite(value)) throw new Error(`The local factory sample contains an invalid value at row ${rowIndex + 2}.`);
      return [column, value];
    }));
  });
  if (rows.length === 0) throw new Error('The local factory sample contains no observations.');
  cachedDataset = {
    dataset_label: 'Local factory sample',
    row_count: rows.length,
    columns,
    preview: rows.slice(0, 12),
    source: 'builtin_demo',
    filename: 'factory-sample.csv',
  };
  return cachedDataset;
}
