// src/models/zonos3/adapter.hpp - the ZONOS 3 adapter: the factory the engine's model registry calls.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::zonos3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::zonos3
