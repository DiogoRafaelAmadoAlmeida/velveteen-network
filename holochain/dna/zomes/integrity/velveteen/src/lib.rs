use hdi::prelude::*;

const MAX_SOURCE_URI_BYTES: usize = 2_048;
const MAX_LICENSE_BYTES: usize = 128;
const MAX_ARCHITECTURE_ID_BYTES: usize = 128;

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

#[derive(Serialize, Deserialize)]
#[serde(tag = "type")]
#[hdk_entry_types]
#[unit_enum(UnitEntryTypes)]
pub enum EntryTypes {
    DatasetProvenance(DatasetProvenance),
    ModelContribution(ModelContribution),
}

#[hdk_link_types]
pub enum LinkTypes {
    DatasetProvenanceById,
    ContributionForDataset,
}

fn is_sha256_id(value: &str) -> bool {
    let Some(hex) = value.strip_prefix("sha256:") else {
        return false;
    };
    hex.len() == 64
        && hex
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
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
    if entry.schema_version != 1 {
        return Some("unsupported model contribution schema version");
    }
    if !is_sha256_id(&entry.contribution_id)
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
        EntryTypes::DatasetProvenance(dataset) => match dataset_provenance_error(&dataset) {
            Some(message) => Ok(ValidateCallbackResult::Invalid(message.to_string())),
            None => Ok(ValidateCallbackResult::Valid),
        },
        EntryTypes::ModelContribution(contribution) => {
            validate_contribution_entry(contribution)
        }
    }
}

fn invalid(message: &str) -> ValidateCallbackResult {
    ValidateCallbackResult::Invalid(message.to_string())
}

fn validate_dataset_contribution_link(
    link_type: LinkTypes,
    action: TypedAction<CreateLinkData>,
) -> ExternResult<ValidateCallbackResult> {
    match link_type {
        LinkTypes::DatasetProvenanceById | LinkTypes::ContributionForDataset => {
            let dataset_id = match String::from_utf8(action.data.tag.0.clone()) {
                Ok(value) if is_sha256_id(&value) => value,
                _ => return Ok(invalid("contribution link tag must be a dataset sha256 identifier")),
            };
            let expected_base: AnyLinkableHash = Path::from(format!("dataset:{dataset_id}"))
                .path_entry_hash()?
                .into();
            if action.data.base_address != expected_base {
                return Ok(invalid("contribution link base does not match its dataset identifier"));
            }
            let target_hash = match ActionHash::try_from(action.data.target_address.clone()) {
                Ok(hash) => hash,
                Err(_) => return Ok(invalid("contribution links must target an action hash")),
            };
            let target_record = must_get_valid_record(target_hash)?;
            match link_type {
                LinkTypes::DatasetProvenanceById => {
                    let dataset = match target_record.entry().to_app_option::<DatasetProvenance>() {
                        Ok(Some(dataset)) => dataset,
                        _ => return Ok(invalid("dataset index links must target a dataset provenance entry")),
                    };
                    if dataset.dataset_id != dataset_id {
                        return Ok(invalid("dataset index tag does not match the provenance entry"));
                    }
                }
                LinkTypes::ContributionForDataset => {
                    let contribution = match target_record.entry().to_app_option::<ModelContribution>() {
                        Ok(Some(contribution)) => contribution,
                        _ => return Ok(invalid("contribution links must target a model contribution entry")),
                    };
                    if contribution.dataset_id != dataset_id {
                        return Ok(invalid("contribution link dataset does not match the contribution record"));
                    }
                }
            }
            Ok(ValidateCallbackResult::Valid)
        }
    }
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
            validate_dataset_contribution_link(link_type, action)
        }
        FlatOp::Link(OpLink::DeleteLink { .. }) => {
            Ok(invalid("provenance and contribution index links cannot be deleted"))
        }
        FlatOp::CreateRecord(OpRecord::CreateLink { link_type, action }) => {
            validate_dataset_contribution_link(link_type, action)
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
            schema_version: 1,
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
