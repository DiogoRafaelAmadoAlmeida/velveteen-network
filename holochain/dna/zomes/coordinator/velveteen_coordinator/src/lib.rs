use hdk::prelude::*;
use velveteen_integrity::{
    AgentPeerProfile, DatasetProvenance, EntryTypes, GenerationVote, LinkTypes, ModelContribution,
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

const MAX_TRANSFER_CHUNK_BYTES: usize = 256 * 1024;
const MAX_TRANSFER_CHUNKS: u32 = 512;
const MAX_TRANSFER_MANIFEST_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContributionTransferSignal {
    Manifest {
        contribution_id: String,
        total_chunks: u32,
        manifest_json: Vec<u8>,
    },
    Chunk {
        contribution_id: String,
        chunk_index: u32,
        total_chunks: u32,
        bytes: Vec<u8>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum PeerSignal {
    Transfer { from_agent: AgentPubKey, signal: ContributionTransferSignal },
    Request { from_agent: AgentPubKey, contribution_id: String },
    Checkpoint { from_agent: AgentPubKey, message: CheckpointMessage },
    Ack { from_agent: AgentPubKey, contribution_id: String },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RemoteTransferSignalInput {
    pub remote_agent: AgentPubKey,
    pub signal: ContributionTransferSignal,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RemoteContributionInput {
    pub remote_agent: AgentPubKey,
    pub contribution_id: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TransferAckInput {
    pub contribution_id: String,
    pub recipient_agent: AgentPubKey,
}

fn valid_contribution_id(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..].bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn check_transfer_signal(signal: &ContributionTransferSignal) -> ExternResult<()> {
    match signal {
        ContributionTransferSignal::Manifest { contribution_id, total_chunks, manifest_json } => {
            if !valid_contribution_id(contribution_id)
                || *total_chunks == 0
                || *total_chunks > MAX_TRANSFER_CHUNKS
                || manifest_json.is_empty()
                || manifest_json.len() > MAX_TRANSFER_MANIFEST_BYTES
            {
                return Err(wasm_error!(WasmErrorInner::Guest("transfer manifest exceeds the Holochain P2P bounds".into())));
            }
        }
        ContributionTransferSignal::Chunk { contribution_id, chunk_index, total_chunks, bytes } => {
            if !valid_contribution_id(contribution_id)
                || *total_chunks == 0
                || *total_chunks > MAX_TRANSFER_CHUNKS
                || *chunk_index >= *total_chunks
                || bytes.is_empty()
                || bytes.len() > MAX_TRANSFER_CHUNK_BYTES
            {
                return Err(wasm_error!(WasmErrorInner::Guest("transfer chunk exceeds the Holochain P2P bounds".into())));
            }
        }
    }
    Ok(())
}

fn remote_unit(response: ZomeCallResponse) -> ExternResult<()> {
    match response {
        ZomeCallResponse::Ok(output) => output.decode().map_err(|error| wasm_error!(error.to_string())),
        ZomeCallResponse::Unauthorized(_, _, _, _) => Err(wasm_error!(WasmErrorInner::Guest(
            "remote Velveteen peer did not authorize this call".into()
        ))),
        _ => Err(wasm_error!(WasmErrorInner::Guest("remote Velveteen peer call failed".into()))),
    }
}

#[hdk_extern]
pub fn init(_: ()) -> ExternResult<InitCallbackResult> {
    let zome_name = zome_info()?.name;
    let mut functions = HashSet::new();
    for function in [
        "receive_contribution_transfer_signal",
        "receive_contribution_transfer_request",
        "receive_contribution_transfer_ack",
        "get_peer_presence",
        "receive_checkpoint_message",
    ] {
        functions.insert((zome_name.clone(), function.into()));
    }
    create_cap_grant(CapGrant::new_zome_call_grant(
        "velveteen-p2p-transfer-v1".into(),
        GrantConstraint::Unrestricted,
        GrantedFunctions::Listed(functions),
    ))?;
    Ok(InitCallbackResult::Pass)
}

#[hdk_extern]
pub fn send_contribution_transfer_signal(input: RemoteTransferSignalInput) -> ExternResult<()> {
    check_transfer_signal(&input.signal)?;
    let response = call_remote(
        input.remote_agent,
        zome_info()?.name,
        "receive_contribution_transfer_signal".into(),
        None,
        input.signal,
    )?;
    remote_unit(response)
}

#[hdk_extern]
pub fn receive_contribution_transfer_signal(signal: ContributionTransferSignal) -> ExternResult<()> {
    check_transfer_signal(&signal)?;
    emit_signal(PeerSignal::Transfer { from_agent: call_info()?.provenance, signal })?;
    Ok(())
}

#[hdk_extern]
pub fn request_contribution_transfer(input: RemoteContributionInput) -> ExternResult<()> {
    if !valid_contribution_id(&input.contribution_id) {
        return Err(wasm_error!(WasmErrorInner::Guest("contribution ID is malformed".into())));
    }
    let response = call_remote(
        input.remote_agent,
        zome_info()?.name,
        "receive_contribution_transfer_request".into(),
        None,
        input.contribution_id,
    )?;
    remote_unit(response)
}

#[hdk_extern]
pub fn receive_contribution_transfer_request(contribution_id: String) -> ExternResult<()> {
    if !valid_contribution_id(&contribution_id) {
        return Err(wasm_error!(WasmErrorInner::Guest("contribution ID is malformed".into())));
    }
    emit_signal(PeerSignal::Request { from_agent: call_info()?.provenance, contribution_id })?;
    Ok(())
}

#[hdk_extern]
pub fn send_contribution_transfer_ack(input: RemoteContributionInput) -> ExternResult<()> {
    let recipient_agent = agent_info()?.agent_initial_pubkey;
    let response = call_remote(
        input.remote_agent,
        zome_info()?.name,
        "receive_contribution_transfer_ack".into(),
        None,
        TransferAckInput { contribution_id: input.contribution_id, recipient_agent },
    )?;
    remote_unit(response)
}

#[hdk_extern]
pub fn receive_contribution_transfer_ack(input: TransferAckInput) -> ExternResult<()> {
    if !valid_contribution_id(&input.contribution_id) || input.recipient_agent != call_info()?.provenance {
        return Err(wasm_error!(WasmErrorInner::Guest("transfer acknowledgement identity is invalid".into())));
    }
    emit_signal(PeerSignal::Ack { from_agent: input.recipient_agent, contribution_id: input.contribution_id })?;
    Ok(())
}

#[hdk_extern]
pub fn get_peer_presence(_: ()) -> ExternResult<()> {
    Ok(())
}

#[hdk_extern]
pub fn probe_peer(remote_agent: AgentPubKey) -> ExternResult<bool> {
    let response = call_remote(remote_agent, zome_info()?.name, "get_peer_presence".into(), None, ())?;
    match response {
        ZomeCallResponse::Ok(output) => output.decode::<()>()
            .map(|_| true)
            .map_err(|error| wasm_error!(error.to_string())),
        ZomeCallResponse::Unauthorized(_, _, _, _) => Ok(false),
        _ => Ok(false),
    }
}

fn dataset_path(dataset_id: &str) -> Path {
    Path::from(format!("dataset:{dataset_id}"))
}

fn ensure_index_path(path: &Path) -> ExternResult<()> {
    path.clone().typed(LinkTypes::Path)?.ensure()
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
    let path = dataset_path(&dataset_id);
    ensure_index_path(&path)?;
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
    let path = dataset_path(&dataset_id);
    ensure_index_path(&path)?;
    create_link(
        path.path_entry_hash()?,
        contribution_action.clone(),
        LinkTypes::ContributionForDataset,
        dataset_id,
    )?;
    let parent_path = Path::from(format!("checkpoint:{parent_checkpoint_id}"));
    ensure_index_path(&parent_path)?;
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
    let path = Path::from(format!("peer:{agent_id}"));
    ensure_index_path(&path)?;
    create_link(
        path.path_entry_hash()?,
        profile_action.clone(),
        LinkTypes::PeerProfilesById,
        agent_id.clone(),
    )?;
    let all_profiles = Path::from("peer-profiles");
    ensure_index_path(&all_profiles)?;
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

#[hdk_extern]
pub fn get_generation_votes(parent: String) -> ExternResult<Vec<(AgentPubKey, GenerationVote)>> {
    let path = Path::from(format!("generation-votes:{parent}"));
    let links = get_links(
        LinkQuery::try_new(path.path_entry_hash()?, LinkTypes::GenerationVotesByParent)?,
        GetStrategy::default(),
    )?;
    let mut votes = Vec::new();
    for link in links.into_iter().take(128) {
        let Ok(hash) = ActionHash::try_from(link.target) else { continue };
        let Some(record) = get(hash, GetOptions::default())? else { continue };
        if let Ok(Some(vote)) = record.entry().to_app_option::<GenerationVote>() {
            votes.push((record.action().author().clone(), vote));
        }
    }
    Ok(votes)
}

#[hdk_extern]
pub fn publish_generation_vote(vote: GenerationVote) -> ExternResult<()> {
    let parent = vote.parent_model_id.clone();
    let path = Path::from(format!("generation-votes:{parent}"));
    ensure_index_path(&path)?;
    let author = agent_info()?.agent_initial_pubkey;
    let entry_hash = hash_entry(&vote)?;
    let links = get_links(
        LinkQuery::try_new(path.path_entry_hash()?, LinkTypes::GenerationVotesByParent)?,
        GetStrategy::Local,
    )?;
    for link in links {
        let Ok(hash) = ActionHash::try_from(link.target) else { continue };
        if let Some(record) = get(hash, GetOptions::local())? {
            if record.action().author() == &author && record.action().entry_hash() == Some(&entry_hash) {
                return Ok(());
            }
        }
    }
    let hash = create_entry(EntryTypes::GenerationVote(vote))?;
    create_link(path.path_entry_hash()?, hash, LinkTypes::GenerationVotesByParent, parent)?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointMessage {
    pub request_id: String,
    pub model_id: String,
    pub kind: String,
    pub payload: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct RemoteCheckpointMessage {
    pub remote_agent: AgentPubKey,
    pub message: CheckpointMessage,
}

fn check_checkpoint_message(message: &CheckpointMessage) -> ExternResult<()> {
    let limit = match message.kind.as_str() {
        "inventory" | "chunk_request" => 256,
        "inventory_response" => 128 * 1024,
        "chunk_response" => 350 * 1024,
        _ => 0,
    };
    if limit == 0 || message.payload.len() > limit
        || !valid_contribution_id(&message.model_id)
        || message.request_id.len() != 32
        || !message.request_id.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(wasm_error!(WasmErrorInner::Guest("invalid checkpoint message".into())));
    }
    Ok(())
}

#[hdk_extern]
pub fn send_checkpoint_message(input: RemoteCheckpointMessage) -> ExternResult<()> {
    check_checkpoint_message(&input.message)?;
    let response = call_remote(
        input.remote_agent, zome_info()?.name, "receive_checkpoint_message".into(), None, input.message,
    )?;
    remote_unit(response)
}

#[hdk_extern]
pub fn receive_checkpoint_message(message: CheckpointMessage) -> ExternResult<()> {
    check_checkpoint_message(&message)?;
    emit_signal(PeerSignal::Checkpoint { from_agent: call_info()?.provenance, message })?;
    Ok(())
}

#[cfg(feature = "sharded-v1")]
mod discovery;
