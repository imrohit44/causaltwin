import type { DiscoveryReportId, PersistedInvestigationId } from '../src/api/workflow';

declare const persistedId: PersistedInvestigationId;
declare const discoveryId: DiscoveryReportId;

const validPersistedId: PersistedInvestigationId = persistedId;
const validDiscoveryId: DiscoveryReportId = discoveryId;
void validPersistedId;
void validDiscoveryId;

// @ts-expect-error Discovery report IDs cannot be used as persisted investigation IDs.
const invalidPersistedId: PersistedInvestigationId = discoveryId;
// @ts-expect-error Persisted investigation IDs cannot be used as discovery report IDs.
const invalidDiscoveryId: DiscoveryReportId = persistedId;
void invalidPersistedId;
void invalidDiscoveryId;
