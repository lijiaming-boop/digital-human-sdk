function(dh_add_coverage_test target_name source_file labels)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE digital_human_core)
    target_include_directories(${target_name} PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    set_target_properties(${target_name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES
        LABELS "unit;coverage;${labels}"
        TIMEOUT 30)
endfunction()

dh_add_coverage_test(voice_interrupt_test voice_interrupt_test.cpp "dialog;audio")
dh_add_coverage_test(musetalk_pcm_test musetalk_pcm_test.cpp "model;audio")
dh_add_coverage_test(conversation_turn_test conversation_turn_test.cpp "dialog")
dh_add_coverage_test(lip_quality_test lip_quality_test.cpp "model;quality")
dh_add_coverage_test(core_infrastructure_coverage_test
    core_infrastructure_coverage_test.cpp "core;observability")
dh_add_coverage_test(streaming_vad_coverage_test
    streaming_vad_coverage_test.cpp "audio")
dh_add_coverage_test(public_api_coverage_test
    public_api_coverage_test.cpp "api")
dh_add_coverage_test(module_contract_coverage_test
    module_contract_coverage_test.cpp "avatar;dialog;model")

set(DH_COVERAGE_TEST_TARGETS
    voice_interrupt_test
    musetalk_pcm_test
    conversation_turn_test
    lip_quality_test
    core_infrastructure_coverage_test
    streaming_vad_coverage_test
    public_api_coverage_test
    module_contract_coverage_test)

if(TARGET dh_network)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_executable(voice_http_cancel_test voice_http_cancel_test.cpp)
        target_link_libraries(voice_http_cancel_test PRIVATE digital_human_core)
        set_target_properties(voice_http_cancel_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
        add_test(NAME voice_http_cancel_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_voice_http_cancel.py $<TARGET_FILE:voice_http_cancel_test>)
        set_tests_properties(voice_http_cancel_test PROPERTIES LABELS "unit;network;dialog" TIMEOUT 10)
        add_executable(musetalk_transport_test musetalk_transport_test.cpp)
        target_include_directories(musetalk_transport_test PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(musetalk_transport_test PRIVATE digital_human_core)
        add_test(NAME musetalk_transport_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/run_musetalk_transport.py $<TARGET_FILE:musetalk_transport_test>)
        set_tests_properties(musetalk_transport_test PROPERTIES LABELS "unit;network;model" TIMEOUT 20)
    endif()
    add_executable(network_contract_coverage_test
        network_contract_coverage_test.cpp)
    target_include_directories(network_contract_coverage_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(network_contract_coverage_test PRIVATE
        digital_human_core dh_network)
    set_target_properties(network_contract_coverage_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME network_contract_coverage_test
        COMMAND network_contract_coverage_test)
    set_tests_properties(network_contract_coverage_test PROPERTIES
        LABELS "unit;coverage;network"
        TIMEOUT 30)
    list(APPEND DH_COVERAGE_TEST_TARGETS network_contract_coverage_test)
endif()

if(TARGET dh_media)
    add_executable(media_contract_coverage_test
        media_contract_coverage_test.cpp)
    target_include_directories(media_contract_coverage_test PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src)
    target_link_libraries(media_contract_coverage_test PRIVATE
        digital_human_core dh_media)
    set_target_properties(media_contract_coverage_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME media_contract_coverage_test
        COMMAND media_contract_coverage_test)
    set_tests_properties(media_contract_coverage_test PROPERTIES
        LABELS "unit;coverage;media"
        TIMEOUT 30)
    list(APPEND DH_COVERAGE_TEST_TARGETS media_contract_coverage_test)
endif()

if(DIGITAL_HUMAN_ENABLE_COVERAGE)
    find_program(GCOVR_EXECUTABLE gcovr)
    if(GCOVR_EXECUTABLE)
        add_custom_target(coverage_report
            COMMAND ${CMAKE_COMMAND} -E make_directory
                ${CMAKE_BINARY_DIR}/coverage
            COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -L coverage
            COMMAND ${GCOVR_EXECUTABLE}
                --root ${PROJECT_SOURCE_DIR}
                --filter ${PROJECT_SOURCE_DIR}/src
                --exclude ${PROJECT_SOURCE_DIR}/tests
                --html-details ${CMAKE_BINARY_DIR}/coverage/index.html
                --xml-pretty --xml ${CMAKE_BINARY_DIR}/coverage/coverage.xml
                --print-summary
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            DEPENDS ${DH_COVERAGE_TEST_TARGETS}
            COMMENT "Run deterministic coverage tests and generate HTML/XML reports")
    else()
        message(WARNING
            "Coverage instrumentation is enabled, but gcovr was not found; "
            "install gcovr to enable the coverage_report target.")
    endif()
endif()

find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME part2_practice_test COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/part2_test.py)
    set_tests_properties(part2_practice_test PROPERTIES LABELS "unit;ielts" TIMEOUT 20)
    add_test(NAME hd_examiner_test COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/hd_examiner_test.py)
    set_tests_properties(hd_examiner_test PROPERTIES LABELS "unit;ielts" TIMEOUT 35)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
        ERROR_QUIET OUTPUT_QUIET RESULT_VARIABLE DH_HAS_NUMPY)
    if(DH_HAS_NUMPY EQUAL 0)
        add_test(NAME ielts_review_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/ielts_review_test.py)
        set_tests_properties(ielts_review_test PROPERTIES LABELS "unit;ielts" TIMEOUT 30)
    endif()
    set(DIGITAL_HUMAN_EN_ASR_TEST_DIR "" CACHE PATH "English NeMo CTC directory with test_wavs/0.wav")
    set(DIGITAL_HUMAN_SCORING_TEST_DIR "" CACHE PATH "Optional independent English ONNX listener directory")
    if(TARGET ielts_part2 AND DIGITAL_HUMAN_EN_ASR_TEST_DIR)
        add_test(NAME part2_english_asr_test COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/part2_test.py $<TARGET_FILE:ielts_part2>
            "${DIGITAL_HUMAN_EN_ASR_TEST_DIR}")
        set_tests_properties(part2_english_asr_test PROPERTIES LABELS "integration;asr;ielts" TIMEOUT 90)
        if(DIGITAL_HUMAN_SCORING_TEST_DIR)
            add_test(NAME ielts_recording_test COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/ielts_review_test.py $<TARGET_FILE:ielts_part2>
                "${DIGITAL_HUMAN_EN_ASR_TEST_DIR}" "${DIGITAL_HUMAN_SCORING_TEST_DIR}")
            set_tests_properties(ielts_recording_test PROPERTIES LABELS "integration;asr;ielts" TIMEOUT 120)
        endif()
    endif()
endif()

if(DIGITAL_HUMAN_SHERPA_ROOT AND DIGITAL_HUMAN_ENABLE_AUDIO_LOADER)
    add_executable(sherpa_stream_test sherpa_stream_test.cpp)
    target_link_libraries(sherpa_stream_test PRIVATE digital_human_core)
    set_target_properties(sherpa_stream_test PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    set(DIGITAL_HUMAN_ASR_TEST_DIR "" CACHE PATH "Zipformer CTC directory with test_wavs/0.wav")
    if(DIGITAL_HUMAN_ASR_TEST_DIR)
        add_test(NAME sherpa_stream_test COMMAND sherpa_stream_test
            "${DIGITAL_HUMAN_ASR_TEST_DIR}" "${DIGITAL_HUMAN_ASR_TEST_DIR}/test_wavs/0.wav")
        set_tests_properties(sherpa_stream_test PROPERTIES LABELS "integration;asr" TIMEOUT 60)
    endif()
endif()
