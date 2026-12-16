//! Separate DNA only. Reject foreign targets, relabelled entries and misrouted links.
use super::{invalid, is_lower_hex, is_sha256_id};
use hdi::prelude::*;

#[hdk_entry_helper]
#[derive(Clone, PartialEq, Eq)]
pub struct DiscoveryItem {
    pub address: String,
    pub prefix: String,
    pub key: String,
    pub body_json: String,
}

pub fn discovery_path(address: &str, prefix: &str) -> ExternResult<EntryHash> {
    if !is_sha256_id(address) || !(1..=64).contains(&prefix.len())
        || !is_lower_hex(prefix, prefix.len()) {
        return Err(wasm_error!(WasmErrorInner::Guest("invalid discovery address".into())));
    }
    // A standalone base, never a shared path directory of all children.
    Path::from(format!("velveteen-discovery-v1:{address}:{prefix}")).path_entry_hash()
}

pub fn validate_item(item: &DiscoveryItem) -> ValidateCallbackResult {
    if !is_sha256_id(&item.address) || !is_sha256_id(&item.key)
        || !(1..=64).contains(&item.prefix.len()) || !item.key[7..].starts_with(&item.prefix)
        || !(1..=4096).contains(&item.body_json.len()) {
        return invalid("malformed discovery entry");
    }
    ValidateCallbackResult::Valid
}

pub fn validate_link(action: TypedAction<CreateLinkData>) -> ExternResult<ValidateCallbackResult> {
    let Ok(target) = ActionHash::try_from(action.data.target_address.clone()) else {
        return Ok(invalid("discovery links require an action hash"));
    };
    let record = must_get_valid_record(target)?;
    let Ok(Some(item)) = record.entry().to_app_option::<DiscoveryItem>() else {
        return Ok(invalid("invalid discovery link target"));
    };
    if record.action().author() != action.author()
        || !matches!(validate_item(&item), ValidateCallbackResult::Valid)
        || action.data.tag.0 != item.key.as_bytes()[7..]
        || action.data.base_address != AnyLinkableHash::from(discovery_path(&item.address, &item.prefix)?) {
        return Ok(invalid("discovery link must preserve author, address and prefix"));
    }
    Ok(ValidateCallbackResult::Valid)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discovery_routes_are_content_bound() {
        let mut row = DiscoveryItem { address: format!("sha256:{}", "f".repeat(64)),
            prefix: "abc".into(), key: format!("sha256:{}", "abcd".repeat(16)), body_json: "{}".into() };
        assert!(matches!(validate_item(&row), ValidateCallbackResult::Valid));
        row.prefix = "abd".into();
        assert!(matches!(validate_item(&row), ValidateCallbackResult::Invalid(_)));
        row.prefix = "a".into();
        row.body_json = "λ".repeat(2049);
        assert!(matches!(validate_item(&row), ValidateCallbackResult::Invalid(_)));
    }
}
