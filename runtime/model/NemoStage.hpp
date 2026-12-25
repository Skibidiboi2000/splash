#pragma once

#include <mutex>
#include <string>

namespace splash::model {

class NemoChonk;

// Serves the head that connected on `fd` through the blocks `model` holds,
// until it leaves. `identity` names its files (NemoChonk::identity). `turn`
// is held while it calls the backend.
void serveNemoStage(NemoChonk &model, const std::string &identity, int fd, std::mutex &turn);

} // namespace splash::model
