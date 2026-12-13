load("@rules_cc//cc:cc_library.bzl", "cc_library")

cc_library(
    name = "config",
    hdrs = ["config.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "transformer",
    srcs = ["transformer.cc"],
    hdrs = ["transformer.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":config",
        "//core:tensor",
        "//ops:math_ops",
    ],
)

cc_library(
    name = "weights",
    srcs = ["weights.cc"],
    hdrs = ["weights.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":config",
        "//core:tensor",
    ],
)
