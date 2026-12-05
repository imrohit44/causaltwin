import type { DiscoveryReportId, EngineerGraphId, GraphSnapshotId, PersistedInvestigationId } from '../src/api/workflow';

declare const persistedId: PersistedInvestigationId;
declare const discoveryId: DiscoveryReportId;
declare const snapshotId: GraphSnapshotId;
declare const engineerGraphId: EngineerGraphId;

const validPersistedId: PersistedInvestigationId = persistedId;
const validDiscoveryId: DiscoveryReportId = discoveryId;
const validSnapshotId: GraphSnapshotId = snapshotId;
const validEngineerGraphId: EngineerGraphId = engineerGraphId;
void validPersistedId;
void validDiscoveryId;
void validSnapshotId;
void validEngineerGraphId;

// @ts-expect-error Discovery report IDs cannot be used as persisted investigation IDs.
const invalidPersistedId: PersistedInvestigationId = discoveryId;
// @ts-expect-error Persisted investigation IDs cannot be used as discovery report IDs.
const invalidDiscoveryId: DiscoveryReportId = persistedId;
// @ts-expect-error Discovery report IDs cannot be used as graph snapshot IDs.
const invalidSnapshotId: GraphSnapshotId = discoveryId;
// @ts-expect-error Engineer graph IDs cannot be used as observational discovery report IDs.
const invalidEngineerGraphId: EngineerGraphId = discoveryId;
void invalidPersistedId;
void invalidDiscoveryId;
void invalidSnapshotId;
void invalidEngineerGraphId;
