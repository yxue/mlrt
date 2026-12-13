load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

cc_library(
    name = "math_ops",
    srcs = ["math_ops.cc"],
    hdrs = ["math_ops.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//core:tensor",
    ],
)

cc_test(
    name = "math_ops_test",
    srcs = ["math_ops_test.cc"],
    deps = [
        ":math_ops",
        "@googletest//:gtest_main",
    ],
)
