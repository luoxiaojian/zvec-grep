//! Private JSONL worker for the frozen OCR composition, bound to one checkout.
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    zg_daemon::components::serve().await
}
