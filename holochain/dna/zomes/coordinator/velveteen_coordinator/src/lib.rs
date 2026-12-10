use hdk::prelude::*;
use velveteen_integrity::{DatasetProvenance, EntryTypes, LinkTypes, ModelContribution};

fn dataset_path(dataset_id: &str) -> Path {
    Path::from(format!("dataset:{dataset_id}"))
}

fn records_for_dataset_id(
    dataset_id: &str,
    link_type: LinkTypes,
) -> ExternResult<Vec<Record>> {
    let path = dataset_path(dataset_id);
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
    Ok(contribution_action)
}

/// Read contribution records indexed under a dataset's deterministic path.
#[hdk_extern]
pub fn get_model_contributions_for_dataset(dataset_id: String) -> ExternResult<Vec<Record>> {
    records_for_dataset_id(&dataset_id, LinkTypes::ContributionForDataset)
}

/// Read published provenance records from the deterministic dataset path.
#[hdk_extern]
pub fn get_dataset_provenance(dataset_id: String) -> ExternResult<Vec<Record>> {
    records_for_dataset_id(&dataset_id, LinkTypes::DatasetProvenanceById)
}
