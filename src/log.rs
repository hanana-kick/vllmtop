/// A message received from a log source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogEvent {
    /// A workload log line.
    Line(String),
    /// A reader diagnostic. Kept separate so it never reaches the metrics parser.
    Error(String),
}
