# Render the plot PDFs from ggplot2.Rmd without knitting the whole document.
#
#   cd ggplot
#   Rscript make_figures.R          # paper (LIPIcs) figures -> ./figures/
#   Rscript make_figures.R ieee     # IEEE single-column     -> ./figures_ieee/
#
# R packages are taken from ../.Rlib first (project-local library), then the
# user/site libraries.
# Set YIELD_RLIB to use another library, e.g. if ../.Rlib was built for a
# different R version (YIELD_RLIB=/path/to/lib Rscript make_figures.R ieee).
local_lib <- normalizePath(Sys.getenv("YIELD_RLIB", "../.Rlib"), mustWork = FALSE)
if (dir.exists(local_lib)) .libPaths(c(local_lib, .libPaths()))

mode <- if (length(commandArgs(TRUE))) commandArgs(TRUE)[1] else "paper"

if (mode == "ieee") {
  # IEEE column = 3.5 in. The figures are included at \columnwidth, i.e. 1:1,
  # so base_size is the final font size in pt (IEEE captions are 8 pt).
  options(
    yield.base_size = 8,
    yield.fig_w     = 3.5,
    yield.fig_h     = 1.4,
    yield.lw        = 0.45,
    yield.pt        = 0.7,
    yield.fig_dir   = "./figures_ieee/",
    # compact legend above the panel instead of an inset box over the data
    yield.theme_extra = ggplot2::theme(
      legend.position      = "top",
      legend.direction     = "horizontal",
      legend.title         = ggplot2::element_blank(),
      legend.key.size      = grid::unit(0.7, "lines"),
      legend.key.spacing.x = grid::unit(3, "pt"),
      legend.margin        = ggplot2::margin(0, 0, 0, 0),
      legend.box.spacing   = grid::unit(1, "pt"),
      legend.background    = ggplot2::element_blank(),
      legend.text          = ggplot2::element_text(size = 7),
      axis.text            = ggplot2::element_text(size = 7),
      plot.title           = ggplot2::element_blank(),
      plot.margin          = ggplot2::margin(1, 3, 1, 1)
    ),
    # CDF figure (appendix): one shared legend above both panels, panels
    # aligned on the y-axis; 2 panels + legend row.
    yield.cdf_arrange = list(common.legend = TRUE, legend = "top", align = "v"),
    yield.cdf_h       = 2.6,
    yield.plot_extra = list(
      # time axes: the date ticks are self-explanatory, drop "Time [days]"
      # single-series plots: no legend (as in the paper figures); without a
      # legend row the top tick label needs some headroom (else clipped)
      pl_yearn_exchange = list(
        ggplot2::labs(y = "Exchange Rate [USDC]"),
        ggplot2::theme(legend.position = "none",
                       axis.title.x = ggplot2::element_blank(),
                       plot.margin  = ggplot2::margin(5, 3, 1, 1))),
      pl_cian_exchange  = list(
        ggplot2::labs(y = "Exchange Rate [ETH]"),
        ggplot2::theme(legend.position = "none",
                       axis.title.x = ggplot2::element_blank(),
                       plot.margin  = ggplot2::margin(5, 3, 1, 1))),
      # CDFs: label the panels (top-left of a CDF is empty; x = left end of
      # the data, -Inf is dropped on a log scale) and put the Yearn dust
      # deposits (down to 5e-6 USD) on ticks: a grid line every decade (in
      # line with the grey vlines of the Rmd), a label every second one
      pl_yearn_cdf = list(
        ggplot2::scale_x_log10(
          breaks = 10^(-5:6),
          labels = c("", "0.0001", "", "0.01", "", "1", "", "100", "",
                     "10K", "", "1M")),
        ggplot2::annotate("text", x = 5e-6, y = 1, label = "Yearn",
                          hjust = 0, vjust = 1, size = 8 / ggplot2::.pt,
                          fontface = "bold"),
        ggplot2::theme(axis.title.x = ggplot2::element_blank())),
      pl_cian_cdf = list(
        ggplot2::annotate("text", x = 24, y = 1, label = "Cian",
                          hjust = 0, vjust = 1, size = 8 / ggplot2::.pt,
                          fontface = "bold")),
      pl_yearn_combined = ggplot2::theme(axis.title.x = ggplot2::element_blank()),
      pl_yearn_protocols_stacked =
        ggplot2::theme(axis.title.x = ggplot2::element_blank()),
      # three long labels: abbreviate the first so the legend fits on one
      # row above the panel (same colours as in ggplot2.Rmd)
      pl_cian_delev_combined = list(
        ggplot2::scale_color_manual(
          values = c("Deleveraged Investments (USD)" = "#B40426",
                     "Net Deposits (USD)"            = "#3B4CC0",
                     "Net Deposits (ETH)"            = "#F7B500"),
          labels = c("Deleveraged Investments (USD)" = "Delev. Investments (USD)",
                     "Net Deposits (USD)"            = "Net Deposits (USD)",
                     "Net Deposits (ETH)"            = "Net Deposits (ETH)")
        ),
        ggplot2::theme(
          axis.title.x         = ggplot2::element_blank(),
          legend.location      = "plot",   # centre on the full figure width
          legend.text          = ggplot2::element_text(
                                   size = 6.5, margin = ggplot2::margin(l = 1.5)),
          legend.key.width     = grid::unit(0.8, "lines"),
          legend.key.spacing.x = grid::unit(4, "pt")
        )
      )
    )
  )
} else if (mode != "paper") {
  stop("unknown mode: ", mode, " (use 'paper' or 'ieee')")
}

script <- tempfile(fileext = ".R")
knitr::purl("ggplot2.Rmd", output = script, quiet = TRUE)
pdf(NULL)  # swallow the on-screen preview prints (no Rplots.pdf)
source(script, echo = FALSE)
invisible(dev.off())
cat("figures written to", getOption("yield.fig_dir", "./figures/"), "\n")
