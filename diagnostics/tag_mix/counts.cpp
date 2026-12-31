#include "training_data_loader_abi.h"
#include "training_data_loader_internal.h"

// The statistics build retains the shuffled entries for each completed batch.
extern "C" bool count_batch(SparseBatchStream* stream, int rows, int files, uint64_t* counts) {
    auto* batch = fetch_next_sparse_batch(stream);
    if (!batch)
        return false;
    bool ok = batch->size == rows && batch->entries_copy.size() == static_cast<size_t>(rows);
    for (const auto& entry : batch->entries_copy) {
        if (entry.report_file >= files) {
            ok = false;
            break;
        }
        ++counts[entry.report_file];
    }
    destroy_sparse_batch(batch);
    return ok;
}
