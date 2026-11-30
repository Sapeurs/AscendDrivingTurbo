set(CMAKE_CXX_FLAGS_DEBUG "")
set(CMAKE_CXX_FLAGS_RELEASE "")

if(NOT DEFINED vendor_name)
  set(vendor_name
      customize
      CACHE STRING "")
endif()
# read ASCEND_HOME_PATH from environment variable, change
# ASCEND_CANN_PACKAGE_PATH to ASCEND_HOME_PATH
if(DEFINED ENV{ASCEND_AICPU_PATH})
  set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_AICPU_PATH})
endif()
if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
  set(ASCEND_CANN_PACKAGE_PATH
      /usr/local/Ascend/latest
      CACHE PATH "")
endif()
# get the ${ASCEND_CANN_PACKAGE_PATH}'s parent path
get_filename_component(ASCEND_PATH ${ASCEND_CANN_PACKAGE_PATH} DIRECTORY)
set(CANN_PATHS "")
# find the target pointed by the soft link
# [cann930] latest/compiler 在 CANN 930 布局下是真实目录而非符号链接，
# EXISTS 只判存在不判类型，READ_SYMLINK 遇真实目录直接报错——改用
# IS_SYMLINK：真实目录跳过软链解析，走下方 "Use new CANN_package" 分支
# 取 $ENV{ASCEND_TOOLKIT_HOME}；旧 CANN（软链布局）行为不变。
if(IS_SYMLINK ${ASCEND_PATH}/latest/compiler)
  file(READ_SYMLINK ${ASCEND_PATH}/latest/compiler ASCEND_COMPILER_PATH)
  if(NOT IS_ABSOLUTE ${ASCEND_COMPILER_PATH})
    set(ASCEND_COMPILER_PATH ${ASCEND_PATH}/latest/${ASCEND_COMPILER_PATH})
  endif()
  get_filename_component(CANN_PATHS ${ASCEND_COMPILER_PATH} DIRECTORY)
endif()

if(NOT CANN_PATHS)
  message(STATUS "Use new CANN_package!")
  set(CANN_PATHS "$ENV{ASCEND_TOOLKIT_HOME}")
endif()

if(NOT EXISTS "${CANN_PATHS}")
  message(FATAL_ERROR "CANN path not found: ${CANN_PATHS}")
endif()

if(NOT DEFINED ASCEND_PYTHON_EXECUTABLE)
  set(ASCEND_PYTHON_EXECUTABLE
      python3
      CACHE STRING "")
endif()
if(DEFINED ENV{BUILD_PYTHON_VERSION})
  set(ASCEND_PYTHON_EXECUTABLE
      python$ENV{BUILD_PYTHON_VERSION}
      CACHE STRING "")
endif()
if(NOT DEFINED ASCEND_COMPUTE_UNIT)
  message(FATAL_ERROR "ASCEND_COMPUTE_UNIT not set in CMakePreset.json !
")
endif()
# find the arch of the machine
execute_process(
  COMMAND uname -m
  COMMAND tr -d '\n'
  OUTPUT_VARIABLE ARCH)
set(ASCEND_TENSOR_COMPILER_PATH ${ASCEND_CANN_PACKAGE_PATH}/compiler)
set(ASCEND_CCEC_COMPILER_PATH ${ASCEND_TENSOR_COMPILER_PATH}/ccec_compiler/bin)
set(ASCEND_AUTOGEN_PATH ${CMAKE_BINARY_DIR}/autogen)
set(ASCEND_AUTOGEN_PATH_ARCH35 ${CMAKE_BINARY_DIR}/autogen_arch35)
set(ASCEND_FRAMEWORK_TYPE tensorflow)
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH})
file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH_ARCH35})
set(CUSTOM_COMPILE_OPTIONS "custom_compile_options.ini")
execute_process(COMMAND rm -rf ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
                COMMAND touch ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS})

execute_process(COMMAND rm -rf ${ASCEND_AUTOGEN_PATH_ARCH35}/${CUSTOM_COMPILE_OPTIONS}
                COMMAND touch ${ASCEND_AUTOGEN_PATH_ARCH35}/${CUSTOM_COMPILE_OPTIONS})

# ==================== 修复 AD_DRIVING_PATH 未定义问题 ====================
# 该变量被 func.cmake / kernels/CMakeLists.txt / ad_driving/csrc/CMakeLists.txt 使用，
# 但项目中从未定义，导致产物被写到根目录 /packages/ 下。
# 用 CMAKE_SOURCE_DIR 保证始终指向项目顶层目录。
if(NOT DEFINED AD_DRIVING_PATH OR AD_DRIVING_PATH STREQUAL "")
  # 必须用 CACHE 变量：普通 set() 在 include() 的根作用域里设置后，无法传到
  # add_subdirectory(ad_driving/csrc) 子目录作用域。CACHE 变量全局可见。
  # 指向包目录 ${CMAKE_SOURCE_DIR}/ad_driving（而非项目根），使 packages/ 与 _C.so
  # 都落在 ad_driving/ 内，与 ad_driving/__init__.py 的 _set_env() 用
  # dirname(__file__) 定位 opapi 库的契约一致（对齐上游 ad_driving 的 AD_DRIVING_PATH
  # = 包目录 的设计）。否则 packages 落在项目根，_set_env 找不到 libcust_opapi.so，
  # 回退到内置 libopapi.so，自定义算子符号缺失。
  set(AD_DRIVING_PATH "${CMAKE_SOURCE_DIR}/ad_driving" CACHE PATH "ad_driving package dir (output dir for packages and _C.so)")
  message(STATUS "AD_DRIVING_PATH auto-set to: ${AD_DRIVING_PATH}")
endif()
# =======================================================================
