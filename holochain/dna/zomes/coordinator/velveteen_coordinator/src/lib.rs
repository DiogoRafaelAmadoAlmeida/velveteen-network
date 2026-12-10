use hdk::prelude::*;
use velveteen_integrity::{
    AgentPeerProfile, DatasetProvenance, EntryTypes, LinkTypes, ModelContribution,
};

#[derive(Debug, Serialize, Deserialize)]
pub struct PeerProfileRecord {
    pub agent_pub_key: AgentPubKey,
    pub action_hash: ActionHash,
    pub profile: AgentPeerProfile,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ContributionRecord {
    pub agent_pub_key: AgentPubKey,
    pub action_hash: ActionHash,
    pub contribution: ModelContribution,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DatasetProvenanceRecord {
    pub action_hash: ActionHash,
    pub dataset: DatasetProvenance,
}

fn dataset_path(dataset_id: &str) -> Path {
    Path::from(format!("dataset:{dataset_id}"))
}

fn records_for_index(path: Path, link_type: LinkTypes) -> ExternResult<Vec<Record>> {
    let links = get_links(
        LinkQuery::try_new(path.path_entry_hash()?, link_type)?,
        GetStrategy::default(),
    )?;
    links
        .into_iter()
        .map(|link| {
            let action_hash = ActionHash::try_from(link.target).map_err(|_| {
                wasm_error!(WasmErrorInner::Guest(
                    "dataset index link target is not an action hash".into()
                ))
            })?;
            get(action_hash, GetOptions::default())?.ok_or_else(|| {
                wasm_error!(WasmErrorInner::Guest(
                    "indexed dataset record is not available".into()
                ))
            })
        })
        .collect()
}

fn peer_profile_record(record: Record) -> ExternResult<PeerProfileRecord> {
    let profile = record
        .entry()
        .to_app_option::<AgentPeerProfile>()
        .map_err(|error| wasm_error!(error))?
        .ok_or_else(|| wasm_error!(WasmErrorInner::Guest("peer index points to a non-profile entry".into())))?;
    Ok(PeerProfileRecord {
        agent_pub_key: record.action().author().clone(),
        action_hash: record.action_address().clone(),
        profile,
    })
}

fn contribution_record(record: Record) -> ExternResult<ContributionRecord> {
    let contribution = record
        .entry()
        .to_app_option::<ModelContribution>()
        .map_err(|error| wasm_error!(error))?
        .ok_or_else(|| wasm_error!(WasmErrorInner::Guest("contribution index points to a non-contribution entry".into())))?;
    Ok(ContributionRecord {
        agent_pub_key: record.action().author().clone(),
        action_hash: record.action_address().clone(),
        contribution,
    })
}

fn dataset_provenance_record(record: Record) -> ExternResult<DatasetProvenanceRecord> {
    let dataset = record
        .entry()
        .to_app_option::<DatasetProvenance>()
        .map_err(|error| wasm_error!(error))?
        .ok_or_else(|| wasm_error!(WasmErrorInner::Guest("dataset index points to a non-provenance entry".into())))?;
    Ok(DatasetProvenanceRecord {
        action_hash: record.action_address().clone(),
        dataset,
    })
}

#[hdk_extern]
pub fn publish_dataset_provenance(dataset: DatasetProvenance) -> ExternResult<ActionHash> {
    let dataset_id = dataset.dataset_id.clone();
    let dataset_action = create_entry(EntryTypes::DatasetProvenance(dataset))?;
    let path = dataset_path(&dataset_id).typed(LinkTypes::DatasetProvenanceById)?;
    path.ensure()?;
    create_link(
        path.path_entry_hash()?,
        dataset_action.clone(),
        LinkTypes::DatasetProvenanceById,
        dataset_id,
    )?;
    Ok(dataset_action)
}

#[hdk_extern]
pub fn publish_model_contribution(
    contribution: ModelContribution,
) -> ExternResult<ActionHash> {
    let dataset_id = contribution.dataset_id.clone();
    let parent_checkpoint_id = contribution.parent_checkpoint_sha256.clone();
    let dataset_record = get(
        contribution.dataset_action_hash.clone(),
        GetOptions::default(),
    )?
    .ok_or_else(|| {
        wasm_error!(WasmErrorInner::Guest(
            "contribution must reference a published dataset provenance record".into()
        ))
    })?;
    let dataset = dataset_record
        .entry()
        .to_app_option::<DatasetProvenance>()
        .map_err(|error| wasm_error!(error))?
        .ok_or_else(|| {
            wasm_error!(WasmErrorInner::Guest(
                "dataset action hash does not reference a dataset provenance record".into()
            ))
        })?;
    if dataset.dataset_id != dataset_id {
        return Err(wasm_error!(WasmErrorInner::Guest(
            "contribution dataset id does not match the referenced provenance record".into()
        )));
    }
    let contribution_action = create_entry(EntryTypes::ModelContribution(contribution))?;
    let path = dataset_path(&dataset_id).typed(LinkTypes::ContributionForDataset)?;
    path.ensure()?;
    create_link(
        path.path_entry_hash()?,
        contribution_action.clone(),
        LinkTypes::ContributionForDataset,
        dataset_id,
    )?;
    let parent_path = Path::from(format!("checkpoint:{parent_checkpoint_id}"))
        .typed(LinkTypes::ContributionsByParentCheckpoint)?;
    parent_path.ensure()?;
    create_link(
        parent_path.path_entry_hash()?,
        contribution_action.clone(),
        LinkTypes::ContributionsByParentCheckpoint,
        parent_checkpoint_id,
    )?;
    Ok(contribution_action)
}

#[hdk_extern]
pub fn publish_agent_peer_profile(profile: AgentPeerProfile) -> ExternResult<ActionHash> {
    let agent_id = profile.agent_id.clone();
    let profile_action = create_entry(EntryTypes::AgentPeerProfile(profile))?;
    let path = Path::from(format!("peer:{agent_id}")).typed(LinkTypes::PeerProfilesById)?;
    path.ensure()?;
    create_link(
        path.path_entry_hash()?,
        profile_action.clone(),
        LinkTypes::PeerProfilesById,
        agent_id.clone(),
    )?;
    let all_profiles = Path::from("peer-profiles").typed(LinkTypes::AllPeerProfiles)?;
    all_profiles.ensure()?;
    create_link(
        all_profiles.path_entry_hash()?,
        profile_action.clone(),
        LinkTypes::AllPeerProfiles,
        agent_id,
    )?;
    Ok(profile_action)
}

/// Read contribution records indexed under a dataset's deterministic path.
#[hdk_extern]
pub fn get_model_contributions_for_dataset(dataset_id: String) -> ExternResult<Vec<Record>> {
    records_for_index(dataset_path(&dataset_id), LinkTypes::ContributionForDataset)
}

/// Read published provenance records from the deterministic dataset path.
#[hdk_extern]
pub fn get_dataset_provenance(dataset_id: String) -> ExternResult<Vec<Record>> {
    records_for_index(dataset_path(&dataset_id), LinkTypes::DatasetProvenanceById)
}

#[hdk_extern]
pub fn get_dataset_provenance_records(
    dataset_id: String,
) -> ExternResult<Vec<DatasetProvenanceRecord>> {
    records_for_index(dataset_path(&dataset_id), LinkTypes::DatasetProvenanceById)?
        .into_iter()
        .map(dataset_provenance_record)
        .collect()
}

#[hdk_extern]
pub fn get_model_contributions_for_parent(
    parent_checkpoint_id: String,
) -> ExternResult<Vec<ContributionRecord>> {
    let path = Path::from(format!("checkpoint:{parent_checkpoint_id}"));
    records_for_index(path, LinkTypes::ContributionsByParentCheckpoint)?
        .into_iter()
        .map(contribution_record)
        .collect()
}

#[hdk_extern]
pub fn get_peer_profiles(agent_id: String) -> ExternResult<Vec<PeerProfileRecord>> {
    let path = Path::from(format!("peer:{agent_id}"));
    records_for_index(path, LinkTypes::PeerProfilesById)?
        .into_iter()
        .map(peer_profile_record)
        .collect()
}

#[hdk_extern]
pub fn get_all_peer_profiles() -> ExternResult<Vec<PeerProfileRecord>> {
    records_for_index(Path::from("peer-profiles"), LinkTypes::AllPeerProfiles)?
        .into_iter()
        .map(peer_profile_record)
        .collect()
}
