# src/models/zonos3/zonos3.cmake - ZONOS 3, a speech model: its kernels, its library and its tests.
add_library(zonos3_kernels STATIC src/models/zonos3/kernels/ops.cu
  src/models/zonos3/audio/blocks.cu src/models/zonos3/audio/encoder.cu src/models/zonos3/audio/linear.cu)
target_include_directories(zonos3_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(zonos3_kernels PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(zonos3_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
add_library(zonos3_text STATIC
  src/models/zonos3/text/unicode.cpp src/models/zonos3/text/tokenizer.cpp src/models/zonos3/text/tags.cpp
  src/models/zonos3/text/prompt.cpp src/models/zonos3/text/sampler.cpp src/models/zonos3/text/chunks.cpp
  src/models/zonos3/text/speech.cpp src/models/zonos3/text/live.cpp src/models/zonos3/text/write.cpp
  src/models/zonos3/text/spoken.cpp
  src/models/zonos3/wav.cpp)
target_include_directories(zonos3_text PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(zonos3_text PUBLIC tokenizer json platform)
add_library(model_zonos3 STATIC
  src/models/zonos3/adapter.cpp src/models/zonos3/program.cpp src/models/zonos3/request.cpp src/models/zonos3/engine.cpp
  src/models/zonos3/backbone.cpp src/models/zonos3/experts.cpp
  src/models/zonos3/audio/codec.cpp src/models/zonos3/audio/codec_encoder.cpp src/models/zonos3/audio/refcomp.cpp
  src/models/zonos3/audio/store.cpp src/models/zonos3/audio/teacher.cpp src/models/zonos3/audio/tensors.cpp
  src/models/zonos3/audio/transformer.cpp src/models/zonos3/audio/wave_encoder.cpp
  src/models/zonos3/audio/waveform.cpp)
target_include_directories(model_zonos3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_zonos3 PUBLIC model zonos3_text tokenizer zonos3_kernels kernels window_gemm core ${_gpu_runtime_target})

if(BUILD_TESTING)
  # text to rows, sampling and chunks against the reference's answers; the loop over a made-up model; WAV files
  add_executable(zonos3_text_test tests/models/zonos3/text/text_test.cpp)
  add_executable(zonos3_speech_test tests/models/zonos3/text/speech_test.cpp)
  add_executable(zonos3_write_test tests/models/zonos3/text/write_test.cpp)
  add_executable(zonos3_wav_test tests/models/zonos3/wav_test.cpp)
  foreach(t zonos3_text_test zonos3_speech_test zonos3_write_test zonos3_wav_test)
    target_link_libraries(${t} PRIVATE zonos3_text)
    basalt_embed_manifest(${t})
  endforeach()
  basalt_cpu_test(NAME zonos3_text_test COMMAND zonos3_text_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/zonos3/text/goldens.json)
  basalt_cpu_test(NAME zonos3_speech_test COMMAND zonos3_speech_test)
  basalt_cpu_test(NAME zonos3_write_test COMMAND zonos3_write_test)
  basalt_cpu_test(NAME zonos3_wav_test COMMAND zonos3_wav_test)
  # which samples of a request go to which sound
  add_executable(zonos3_request_test tests/models/zonos3/request_test.cpp)
  target_include_directories(zonos3_request_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(zonos3_request_test PRIVATE model_zonos3 ${_gpu_runtime_target})
  basalt_embed_manifest(zonos3_request_test)
  basalt_cpu_test(NAME zonos3_request_test COMMAND zonos3_request_test)
  # the language model against rows and logits of the reference implementation (not a ctest: needs the pack)
  add_executable(zonos3_backbone_parity tests/models/zonos3/backbone_parity.cpp)
  target_include_directories(zonos3_backbone_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(zonos3_backbone_parity PRIVATE model_zonos3 ${_gpu_runtime_target})
  # the sound kernels against plain loops; the sound parts against the reference's answers (not a ctest: needs the files)
  add_executable(zonos3_audio_kernel_parity tests/models/zonos3/audio/kernel_parity.cpp)
  add_executable(zonos3_audio_model_parity tests/models/zonos3/audio/model_parity.cpp)
  add_executable(zonos3_codec_encoder_parity tests/models/zonos3/audio/codec_encoder_parity.cpp)
  foreach(t zonos3_audio_kernel_parity zonos3_audio_model_parity zonos3_codec_encoder_parity)
    target_include_directories(${t} PRIVATE ${_gpu_include_directories})
    target_link_libraries(${t} PRIVATE model_zonos3 ${_gpu_runtime_target})
  endforeach()
  basalt_gpu_test(NAME zonos3_audio_kernel_parity COMMAND zonos3_audio_kernel_parity)
endif()
