use hdi::prelude::*;

#[cfg(feature = "sharded-v1")]
mod discovery;
#[cfg(feature = "sharded-v1")]
pub use discovery::{discovery_path, DiscoveryItem};
use sha2::{Digest, Sha256};

const MAX_SOURCE_URI_BYTES: usize = 2_048;
const MAX_LICENSE_BYTES: usize = 128;
const MAX_ARCHITECTURE_ID_BYTES: usize = 128;

#[hdk_entry_helper]
#[derive(Clone, PartialEq, Eq)]
pub struct AgentPeerProfile {
    pub schema_version: u8,
    /// SHA-256 identifier of the raw Ed25519 key used to sign contribution bundles.
    pub agent_id: String,
    /// Raw Ed25519 public key encoded as 64 lowercase hexadecimal characters.
    pub signing_public_key: String,
    /// Holochain agent key this Ed25519 key explicitly signs as its counterpart.
    pub holochain_agent_pubkey: String,
    /// Ed25519 signature over the profile fields and Holochain agent key.
    pub signing_proof: String,
    /// Unix time after which peers should stop using this profile.
    pub expires_at_unix_seconds: u64,
}

#[hdk_entry_helper]
#[derive(Clone, PartialEq, Eq)]
pub struct DatasetProvenance {
    pub schema_version: u8,
    /// SHA-256 of the normalized, deduplicated dataset representation.
    pub dataset_id: String,
    /// Hash of the immutable data-preparation manifest retained by the publisher.
    pub manifest_sha256: String,
    /// SPDX identifier or a clearly marked custom license label.
    pub license: String,
    /// Public source URL or a stable project-specific citation.
    pub source_uri: String,
    pub training_examples: u64,
    pub validation_examples: u64,
}

#[hdk_entry_helper]
#[derive(Clone, PartialEq, Eq)]
pub struct ModelContribution {
    pub schema_version: u8,
    /// Identifier of the Ed25519 key bound to the action author's Holochain agent profile.
    pub agent_id: String,
    /// Stable content-derived identifier for this contribution record.
    pub contribution_id: String,
    /// Hashes identify artifacts; weights and training data are never stored in the DHT.
    pub parent_checkpoint_sha256: String,
    pub checkpoint_sha256: String,
    pub update_sha256: String,
    pub architecture_id: String,
    pub tokenizer_id: String,
    pub dataset_id: String,
    /// Action hash of the published DatasetProvenance entry for dataset_id.
    pub dataset_action_hash: ActionHash,
    pub training_steps: u64,
    pub training_tokens: u64,
    /// Losses are stored as nonnegative millionths to keep validation finite and deterministic.
    pub training_loss_micros: u64,
    pub validation_loss_micros: u64,
}

#[hdk_entry_helper]
#[derive(Clone, PartialEq, Eq)]
pub struct GenerationVote {
    pub parent_model_id: String,
    pub envelope_json: String,
}

// HDI generates flat enum conversions before processing variant-level cfg.
// Select the complete type lists before invoking either procedural macro.
macro_rules! schema {
    ($($extra:ident, $link:ident)?) => {
        #[derive(Serialize, Deserialize)]
        #[serde(tag = "type")]
        #[hdk_entry_types]
        #[unit_enum(UnitEntryTypes)]
        pub enum EntryTypes {
            DatasetProvenance(DatasetProvenance),
            ModelContribution(ModelContribution),
            AgentPeerProfile(AgentPeerProfile),
            GenerationVote(GenerationVote),
            $($extra($extra),)?
        }

        #[hdk_link_types]
        pub enum LinkTypes {
            Path,
            DatasetProvenanceById,
            ContributionForDataset,
            ContributionsByParentCheckpoint,
            PeerProfilesById,
            AllPeerProfiles,
            GenerationVotesByParent,
            $($link,)?
        }
    };
}

#[cfg(feature = "sharded-v1")]
schema!(DiscoveryItem, DiscoveryByPrefix);
#[cfg(not(feature = "sharded-v1"))]
schema!();

fn is_sha256_id(value: &str) -> bool {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_lower_hex(value: &str, expected_len: usize) -> bool {
    value.len() == expected_len
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn is_holochain_agent_key(value: &str) -> bool {
    value.len() == 53
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn peer_profile_error(profile: &AgentPeerProfile) -> Option<&'static str> {
    if profile.schema_version != 2 {
        return Some("unsupported peer profile schema version");
    }
    if !is_sha256_id(&profile.agent_id)
        || !is_lower_hex(&profile.signing_public_key, 64)
        || !is_holochain_agent_key(&profile.holochain_agent_pubkey)
        || !is_lower_hex(&profile.signing_proof, 128)
    {
        return Some("peer profile signing identity is malformed");
    }
    let mut decoded_key = Vec::with_capacity(32);
    for pair in profile.signing_public_key.as_bytes().chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)? as u8;
        let lo = (pair[1] as char).to_digit(16)? as u8;
        decoded_key.push((hi << 4) | lo);
    }
    let digest = Sha256::digest(&decoded_key);
    let expected_id = format!("sha256:{}", hex_digest(&digest));
    if profile.agent_id != expected_id {
        return Some("peer profile agent ID does not match its signing public key");
    }
    if profile.expires_at_unix_seconds == 0 {
        return Some("peer profile expiry is malformed");
    }
    None
}

fn is_bounded_text(value: &str, max_bytes: usize) -> bool {
    !value.trim().is_empty()
        && value.len() <= max_bytes
        && !value.chars().any(char::is_control)
}

fn dataset_provenance_error(entry: &DatasetProvenance) -> Option<&'static str> {
    if entry.schema_version != 1 {
        return Some("unsupported dataset provenance schema version");
    }
    if !is_sha256_id(&entry.dataset_id) || !is_sha256_id(&entry.manifest_sha256) {
        return Some("dataset and manifest identifiers must use sha256:<64 lowercase hex>");
    }
    if !is_bounded_text(&entry.license, MAX_LICENSE_BYTES) {
        return Some("license is empty, oversized, or contains control characters");
    }
    if !is_bounded_text(&entry.source_uri, MAX_SOURCE_URI_BYTES) {
        return Some("source reference is empty, oversized, or contains control characters");
    }
    if entry.training_examples == 0 || entry.validation_examples == 0 {
        return Some("dataset must declare nonempty training and validation splits");
    }
    if entry.training_examples.checked_add(entry.validation_examples).is_none() {
        return Some("dataset example count overflows u64");
    }
    None
}

fn model_contribution_error(entry: &ModelContribution) -> Option<&'static str> {
    if entry.schema_version != 2 {
        return Some("unsupported model contribution schema version");
    }
    if !is_sha256_id(&entry.agent_id)
        || !is_sha256_id(&entry.contribution_id)
        || !is_sha256_id(&entry.parent_checkpoint_sha256)
        || !is_sha256_id(&entry.checkpoint_sha256)
        || !is_sha256_id(&entry.update_sha256)
        || !is_sha256_id(&entry.tokenizer_id)
        || !is_sha256_id(&entry.dataset_id)
    {
        return Some("artifact, tokenizer, contribution, and dataset identifiers must use sha256:<64 lowercase hex>");
    }
    if !is_bounded_text(&entry.architecture_id, MAX_ARCHITECTURE_ID_BYTES) {
        return Some("architecture identifier is empty, oversized, or contains control characters");
    }
    if entry.training_steps == 0 || entry.training_tokens == 0 {
        return Some("model contribution must record nonzero training steps and tokens");
    }
    if entry.training_loss_micros == 0 || entry.validation_loss_micros == 0 {
        return Some("loss values must be positive millionths");
    }
    None
}


fn validate_contribution_entry(
    contribution: ModelContribution,
) -> ExternResult<ValidateCallbackResult> {
    if let Some(message) = model_contribution_error(&contribution) {
        return Ok(invalid(message));
    }
    let dataset_record = must_get_valid_record(contribution.dataset_action_hash.clone())?;
    let dataset = match dataset_record
        .entry()
        .to_app_option::<DatasetProvenance>()
    {
        Ok(Some(dataset)) => dataset,
        _ => return Ok(invalid("contribution must reference a valid dataset provenance entry")),
    };
    if dataset.dataset_id != contribution.dataset_id {
        return Ok(invalid("contribution dataset id does not match its provenance entry"));
    }
    Ok(ValidateCallbackResult::Valid)
}

fn validate_entry(entry: EntryTypes) -> ExternResult<ValidateCallbackResult> {
    match entry {
        #[cfg(feature = "sharded-v1")]
        EntryTypes::DiscoveryItem(item) => Ok(discovery::validate_item(&item)),
        EntryTypes::GenerationVote(vote) => {
            if !is_sha256_id(&vote.parent_model_id) || vote.envelope_json.is_empty()
                || vote.envelope_json.len() > 16384 {
                return Ok(invalid("invalid generation vote envelope"));
            }
            Ok(ValidateCallbackResult::Valid)
        }
        EntryTypes::DatasetProvenance(dataset) => match dataset_provenance_error(&dataset) {
            Some(message) => Ok(ValidateCallbackResult::Invalid(message.to_string())),
            None => Ok(ValidateCallbackResult::Valid),
        },
        EntryTypes::ModelContribution(contribution) => {
            validate_contribution_entry(contribution)
        }
        EntryTypes::AgentPeerProfile(profile) => match peer_profile_error(&profile) {
            Some(message) => Ok(invalid(message)),
            None => Ok(ValidateCallbackResult::Valid),
        },
    }
}

fn invalid(message: &str) -> ValidateCallbackResult {
    ValidateCallbackResult::Invalid(message.to_string())
}

fn validate_index_link(
    link_type: LinkTypes,
    action: TypedAction<CreateLinkData>,
) -> ExternResult<ValidateCallbackResult> {
    #[cfg(feature = "sharded-v1")]
    if matches!(link_type, LinkTypes::DiscoveryByPrefix) {
        return discovery::validate_link(action);
    }
    if matches!(link_type, LinkTypes::Path) {
        return Ok(ValidateCallbackResult::Valid);
    }
    let tag = match String::from_utf8(action.data.tag.0.clone()) {
        Ok(value) if is_sha256_id(&value) => value,
        _ => return Ok(invalid("index link tag must be a SHA-256 identifier")),
    };
    let expected_base: AnyLinkableHash = match link_type {
        #[cfg(feature = "sharded-v1")]
        LinkTypes::DiscoveryByPrefix => return Ok(invalid("unexpected discovery link")),
        LinkTypes::Path => return Ok(ValidateCallbackResult::Valid),
        LinkTypes::DatasetProvenanceById | LinkTypes::ContributionForDataset => {
            Path::from(format!("dataset:{tag}")).path_entry_hash()?.into()
        }
        LinkTypes::ContributionsByParentCheckpoint => {
            Path::from(format!("checkpoint:{tag}")).path_entry_hash()?.into()
        }
        LinkTypes::PeerProfilesById => {
            Path::from(format!("peer:{tag}")).path_entry_hash()?.into()
        }
        LinkTypes::AllPeerProfiles => Path::from("peer-profiles").path_entry_hash()?.into(),
        LinkTypes::GenerationVotesByParent => Path::from(format!("generation-votes:{tag}")).path_entry_hash()?.into(),
    };
    if action.data.base_address != expected_base {
        return Ok(invalid("index link base does not match its identifier"));
    }
    let target_hash = match ActionHash::try_from(action.data.target_address.clone()) {
        Ok(hash) => hash,
        Err(_) => return Ok(invalid("index links must target an action hash")),
    };
    let target_record = must_get_valid_record(target_hash)?;
    match link_type {
        #[cfg(feature = "sharded-v1")]
        LinkTypes::DiscoveryByPrefix => return Ok(invalid("unexpected discovery link")),
        LinkTypes::Path => return Ok(ValidateCallbackResult::Valid),
        LinkTypes::GenerationVotesByParent => {
            let vote = match target_record.entry().to_app_option::<GenerationVote>() {
                Ok(Some(vote)) => vote,
                _ => return Ok(invalid("generation index must target a vote")),
            };
            if vote.parent_model_id != tag || target_record.action().author() != action.author() {
                return Ok(invalid("generation vote index must match the parent and author"));
            }
        }
        LinkTypes::DatasetProvenanceById => {
            let dataset = match target_record.entry().to_app_option::<DatasetProvenance>() {
                Ok(Some(dataset)) => dataset,
                _ => return Ok(invalid("dataset index links must target a dataset provenance entry")),
            };
            if dataset.dataset_id != tag {
                return Ok(invalid("dataset index tag does not match the provenance entry"));
            }
        }
        LinkTypes::ContributionForDataset => {
            let contribution = match target_record.entry().to_app_option::<ModelContribution>() {
                Ok(Some(contribution)) => contribution,
                _ => return Ok(invalid("contribution links must target a model contribution entry")),
            };
            if contribution.dataset_id != tag {
                return Ok(invalid("contribution link dataset does not match the contribution record"));
            }
        }
        LinkTypes::ContributionsByParentCheckpoint => {
            let contribution = match target_record.entry().to_app_option::<ModelContribution>() {
                Ok(Some(contribution)) => contribution,
                _ => return Ok(invalid("parent index links must target a model contribution entry")),
            };
            if contribution.parent_checkpoint_sha256 != tag {
                return Ok(invalid("parent index tag does not match the contribution lineage"));
            }
        }
        LinkTypes::PeerProfilesById | LinkTypes::AllPeerProfiles => {
            let profile = match target_record.entry().to_app_option::<AgentPeerProfile>() {
                Ok(Some(profile)) => profile,
                _ => return Ok(invalid("peer profile links must target a peer profile entry")),
            };
            if profile.agent_id != tag {
                return Ok(invalid("peer profile index tag does not match the profile identity"));
            }
        }
    }
    Ok(ValidateCallbackResult::Valid)
}

/// Deterministic DHT validation for provenance and contribution metadata.
/// Large datasets, model weights, and optimizer state stay outside Holochain.
#[hdk_extern]
pub fn validate(op: Op) -> ExternResult<ValidateCallbackResult> {
    match op.flattened::<EntryTypes, LinkTypes>()? {
        FlatOp::CreateEntry(OpEntry::CreateEntry { app_entry, .. }) => validate_entry(app_entry),
        FlatOp::CreateRecord(OpRecord::CreateEntry { app_entry, .. }) => validate_entry(app_entry),
        FlatOp::Update(_) => Ok(invalid("provenance and model contribution entries are immutable")),
        FlatOp::Delete(_) => Ok(invalid("provenance and model contribution entries cannot be deleted")),
        FlatOp::CreateRecord(OpRecord::UpdateEntry { .. }) => {
            Ok(invalid("provenance and model contribution entries are immutable"))
        }
        FlatOp::CreateRecord(OpRecord::DeleteEntry { .. }) => {
            Ok(invalid("provenance and model contribution entries cannot be deleted"))
        }
        FlatOp::Link(OpLink::CreateLink { link_type, action }) => {
            validate_index_link(link_type, action)
        }
        FlatOp::Link(OpLink::DeleteLink { .. }) => {
            Ok(invalid("provenance and contribution index links cannot be deleted"))
        }
        FlatOp::CreateRecord(OpRecord::CreateLink { link_type, action }) => {
            validate_index_link(link_type, action)
        }
        FlatOp::CreateRecord(OpRecord::DeleteLink { .. }) => {
            Ok(invalid("provenance and contribution index links cannot be deleted"))
        }
        _ => Ok(ValidateCallbackResult::Valid),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash_id(byte: char) -> String {
        format!("sha256:{}", byte.to_string().repeat(64))
    }

    fn valid_dataset() -> DatasetProvenance {
        DatasetProvenance {
            schema_version: 1,
            dataset_id: hash_id('a'),
            manifest_sha256: hash_id('b'),
            license: "CC0-1.0".into(),
            source_uri: "https://example.invalid/fixture".into(),
            training_examples: 6,
            validation_examples: 2,
        }
    }

    fn valid_contribution() -> ModelContribution {
        ModelContribution {
            schema_version: 2,
            agent_id: hash_id('a'),
            contribution_id: hash_id('a'),
            parent_checkpoint_sha256: hash_id('b'),
            checkpoint_sha256: hash_id('c'),
            update_sha256: hash_id('d'),
            architecture_id: "velveteen-transformer:v1".into(),
            tokenizer_id: hash_id('e'),
            dataset_id: hash_id('f'),
            dataset_action_hash: ActionHash::from_raw_36(vec![0u8; 36]),
            training_steps: 1,
            training_tokens: 32,
            training_loss_micros: 5_000_000,
            validation_loss_micros: 5_100_000,
        }
    }

    #[test]
    fn accepts_well_formed_provenance_and_contribution() {
        assert_eq!(dataset_provenance_error(&valid_dataset()), None);
        assert_eq!(model_contribution_error(&valid_contribution()), None);
    }

    #[test]
    fn rejects_bad_hashes_empty_splits_and_overflow() {
        let mut dataset = valid_dataset();
        dataset.dataset_id = "sha256:ABC".into();
        assert!(dataset_provenance_error(&dataset).is_some());

        let mut dataset = valid_dataset();
        dataset.validation_examples = 0;
        assert!(dataset_provenance_error(&dataset).is_some());

        let mut dataset = valid_dataset();
        dataset.training_examples = u64::MAX;
        assert!(dataset_provenance_error(&dataset).is_some());

        let mut contribution = valid_contribution();
        contribution.checkpoint_sha256 = "sha256:bad".into();
        assert!(model_contribution_error(&contribution).is_some());
    }
}
