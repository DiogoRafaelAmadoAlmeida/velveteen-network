//! Opt-in DNA. The original, packaged coordinator keeps its historical ABI.
use super::*;
use velveteen_integrity::{discovery_path, DiscoveryItem};

const PAGE_SIZE: usize = 16;
const SPLIT_AT: usize = 8;

#[derive(Debug, Serialize, Deserialize)]
pub struct PageKey {
    pub address: String,
    pub prefix: String,
    pub known: Vec<ActionHash>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Page {
    pub address: String,
    pub prefix: String,
    pub split: bool,
    pub overflow: bool,
    pub missing: usize,
    pub links: usize,
    pub unchanged: bool,
    pub actions: Vec<ActionHash>,
    pub rows: Vec<(AgentPubKey, DiscoveryItem)>,
}

fn error(message: &str) -> WasmError {
    wasm_error!(WasmErrorInner::Guest(message.into()))
}

fn query_for(address: &str, prefix: &str) -> ExternResult<LinkQuery> {
    let (base, filter) = prefix.split_once(':').unwrap_or((prefix, prefix));
    if !filter.starts_with(base) || filter.len() > 64
        || !filter.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err(error("invalid discovery tag filter"));
    }
    Ok(LinkQuery::try_new(discovery_path(address, base)?, LinkTypes::DiscoveryByPrefix)?
        .tag_prefix(LinkTag::new(filter.as_bytes().to_vec())))
}

#[hdk_extern]
pub fn discovery_page_v1(input: PageKey) -> ExternResult<Page> {
    if input.known.len() > PAGE_SIZE {
        return Err(error("too many prior link hashes"));
    }
    let query = query_for(&input.address, &input.prefix)?;
    let count = count_links(query.clone())?;
    let mut result = Page {
        split: count >= SPLIT_AT && input.prefix.len() < 64,
        overflow: count > PAGE_SIZE, missing: 0, links: count, rows: Vec::new(),
        unchanged: false, actions: Vec::new(),
        address: input.address, prefix: input.prefix,
    };
    if result.overflow {
        // The caller must narrow the tag on this base before fetching any bodies.
        return Ok(result);
    }
    let links = get_links(query, GetStrategy::default())?;
    if links.len() > PAGE_SIZE {
        result.overflow = true;
        result.split = true;
        result.links = links.len();
        return Ok(result);
    }
    result.links = count.max(links.len());
    result.split = result.links >= SPLIT_AT && result.prefix.len() < 64;
    result.missing = count.saturating_sub(links.len());
    result.actions = links.iter().map(|link| link.create_link_hash.clone()).collect();
    result.actions.sort();
    if result.missing == 0 && !input.known.is_empty() && input.known == result.actions {
        result.unchanged = true;
        return Ok(result);
    }
    for link in links {
        let hash = ActionHash::try_from(link.target).map_err(|_| error("invalid discovery target"))?;
        let Some(record) = get(hash, GetOptions::default())? else {
            result.missing += 1;
            continue;
        };
        let row = record.entry().to_app_option::<DiscoveryItem>()
            .map_err(|_| error("invalid discovery entry"))?
            .ok_or_else(|| error("missing discovery entry"))?;
        if record.action().author() != &link.author || row.address != result.address
            || row.prefix != result.prefix.split(':').next().unwrap_or("")
            || row.key.as_bytes().get(7..) != Some(&link.tag.0[..]) {
            return Err(error("incorrect discovery routing or author"));
        }
        result.rows.push((link.author, row));
    }
    Ok(result)
}

#[hdk_extern]
pub fn discovery_publish_v1(item: DiscoveryItem) -> ExternResult<bool> {
    if !super::valid_contribution_id(&item.key) || !item.key[7..].starts_with(&item.prefix)
        || item.body_json.is_empty() || item.body_json.len() > 4096 {
        return Err(error("invalid discovery write"));
    }
    let query = query_for(&item.address, &item.prefix)?;
    let count = count_links(query)?;
    if count >= SPLIT_AT {
        return Ok(false); // Backpressure. The caller follows the next nibble.
    }
    let base = discovery_path(&item.address, &item.prefix)?;
    let tag = LinkTag::new(item.key.as_bytes()[7..].to_vec());
    let hash = create_entry(EntryTypes::DiscoveryItem(item))?;
    create_link(base, hash, LinkTypes::DiscoveryByPrefix, tag)?;
    Ok(true)
}

#[hdk_extern]
pub fn publish_keyed_profile_v1(profile: AgentPeerProfile) -> ExternResult<ActionHash> {
    let id = profile.agent_id.clone();
    let action = create_entry(EntryTypes::AgentPeerProfile(profile))?;
    let base = Path::from(format!("peer:{id}")).path_entry_hash()?;
    create_link(base, action.clone(), LinkTypes::PeerProfilesById, id)?;
    Ok(action)
}
