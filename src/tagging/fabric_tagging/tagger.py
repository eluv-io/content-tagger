import contextvars
import threading
import time
import queue
from dataclasses import dataclass
from typing import Any
from datetime import datetime
from uuid import uuid4 as uuid
import os
import json
from src.common.logging.timing import timeit

from src.fetch.model import *
from src.tag_containers.session import TagSession
from src.tag_containers.model import ContainerRequest, Progress
from src.tag_containers.factory import ContainerFactory
from src.tagging.fabric_tagging.source_resolver import SourceResolver
from src.tagging.scheduling.scheduler import ContainerScheduler
from src.common.content import Content
from src.common.model import ModelConfig, ModelConfigStore
from src.common.errors import *
from src.fetch.factory import FetchFactory
from src.tagging.uploading.align import adjust_progress_sources, align_tags, get_duration_tagged
from src.tags.datastore.abstract import Datastore
from src.tags.delete import delete_tags_by_model
from src.tagging.fabric_tagging.message_types import *
from src.tagging.fabric_tagging.job_state import *
from src.tagging.fabric_tagging.model import *
from src.tagging.uploading.uploader import Uploader

from src.common.logging import logger
from src.tags.track_resolver import TrackResolver
from src.tags.vectorstore.factory import VectorstoreFactory

logger = logger.bind(name="Fabric Tagger")

@dataclass
class Message:
    """Passed to the Fabric Tagger actor thread"""
    data: Request
    response_mailbox: queue.Queue

@dataclass
class Response:
    """Response from the Fabric Tagger actor thread"""
    data: Any
    error: Exception | None


class TaggerWorker:
    """
    Handles the flow of downloading data from fabric, tagging, and uploading

    Manages a single actor thread which processes all requests sequentially.

    Spawns extra threads as needed for IO bound requests to avoid blocking main thread. 
    """

    def __init__(
        self,
        system_tagger: ContainerScheduler,
        container_factory: ContainerFactory,
        model_configs: ModelConfigStore,
        tagstore: Datastore,
        vectorstores: VectorstoreFactory,
        fetcher: FetchFactory,
        track_resolver: TrackResolver,
        source_resolver: SourceResolver,
        cfg: TaggerWorkerConfig,
    ):

        self.system_tagger = system_tagger
        self.container_factory = container_factory
        self.model_configs = model_configs
        self.tagstore = tagstore
        self.vectorstores = vectorstores
        self.fetcher = fetcher
        self.track_resolver = track_resolver
        self.source_resolver = source_resolver
        self.cfg = cfg

        self.jobstore = JobStore()
        self.shutdown_signal = False

        self.mailbox = queue.Queue()
        
        self.actor_thread = threading.Thread(target=self._actor_loop, daemon=True)
        self.actor_thread.start()

        self._upload_lock = threading.Lock()
        self._schedule_upload_tick()
        self._schedule_heartbeat()

    def tag(self, q: Content, args: TagArgs, tenant: str, log_context: dict = {}) -> TagStartResult:
        request = TagRequest(q=q, args=args, tenant=tenant, log_context=log_context)
        return self._submit(request)

    def status(self, qid: str) -> list[TagStatusResult]:
        request = StatusRequest(qid=qid)
        return self._submit(request)

    def stop(self, qid: str, feature: str | None) -> list[TagStopResult]:
        request = StopRequest(qid=qid, feature=feature, status="Stopped")
        return self._submit(request)

    def cleanup(self) -> None:
        request = CleanupRequest()
        self._submit(request)
        self.actor_thread.join(timeout=5.0)

    def has_room(self, feature: str, tenant: str) -> bool:
        """Checks if this model is served here and the system has the resources to start tagging with it now."""
        model_config = self.model_configs.snapshot().get(feature)
        if model_config is None:
            return False
        return self.system_tagger.has_room(model_config.resources)

    def shutdown_requested(self) -> bool:
        return self.shutdown_signal
    
    def _submit(self, req: Request) -> Any:
        """synchronous request - adds a message to the mailbox and blocks till it gets a response"""
        if not isinstance(req, StatusRequest):
            logger.info("submitting synchronous request", request=req, queue_size=self.mailbox.qsize())
        if self.shutdown_requested():
            raise RuntimeError("TaggerWorker received shutdown signal, cannot accept new requests")
        caller_mailbox = queue.Queue()
        message = Message(req, caller_mailbox)
        self.mailbox.put(message)
        response = caller_mailbox.get()
        if response.error:
            # actor stores the exception in the response so it can be safely re-raised here in the caller thread
            raise response.error
        return response.data

    def _submit_async(self, req: Request) -> None:
        """asynchronous request - adds a message to the mailbox and returns immediately."""
        if not isinstance(req, (UploadTick, HeartbeatTick)):
            logger.info("submitting async request", request=req, queue_size=self.mailbox.qsize())
        message = Message(req, queue.Queue())
        self.mailbox.put(message)

    def _schedule_upload_tick(self):
        if not self.shutdown_requested():
            self.upload_timer = threading.Timer(0.2, lambda: self._submit_async(UploadTick()))
            self.upload_timer.start()

    def _schedule_heartbeat(self):
        if not self.shutdown_requested():
            self.heartbeat_timer = threading.Timer(
                self.cfg.heartbeat_interval,
                lambda: self._submit_async(HeartbeatTick(created_at=time.time()))
            )
            self.heartbeat_timer.daemon = True
            self.heartbeat_timer.start()

    def _actor_loop(self):
        """Main actor loop - processes all messages sequentially"""
        logger.info("TaggerWorker actor started")

        while not self.shutdown_requested():
            try:
                message = self.mailbox.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._handle_message(message)
            except Exception as e:
                logger.opt(exception=e).error("error in actor loop", request=str(message.data))
                time.sleep(0.2)

        logger.info("TaggerWorker actor shutting down")

    def _handle_message(self, message: Message):
        with logger.contextualize(**self._message_log_context(message.data)):
            self._dispatch_message(message)

    def _message_log_context(self, req: Request) -> dict:
        if isinstance(req, TagRequest):
            return {"qid": req.q.qid, "model": req.args.feature, **req.log_context}
        jobid = getattr(req, "job_id", None)
        if isinstance(jobid, JobID):
            job = self.jobstore.active_jobs.get(jobid) or self.jobstore.inactive_jobs.get(jobid)
            return job.log_context() if job else {"qid": jobid.qid, "model": jobid.feature}
        if isinstance(req, StopRequest):
            matches = [j for jid, j in self.jobstore.active_jobs.items()
                       if jid.qid == req.qid and req.feature in (None, jid.feature)]
            if len(matches) == 1:
                return matches[0].log_context()
            return {"qid": req.qid, "model": req.feature}
        if isinstance(req, StatusRequest):
            return {"qid": req.qid}
        return {}

    def _spawn(self, target, *args) -> None:
        """Start a daemon thread that inherits the caller's log context."""
        ctx = contextvars.copy_context()
        threading.Thread(target=ctx.run, args=(target, *args), daemon=True).start()

    def _dispatch_message(self, message: Message):
        try:
            if isinstance(message.data, TagRequest):
                with timeit(f"handling tag request: {message.data}", min_duration=0.25):
                    self._handle_tag_request(message)
            elif isinstance(message.data, StatusRequest):
                self._handle_status_request(message)
            elif isinstance(message.data, StopRequest):
                self._handle_stop_request(message)
            elif isinstance(message.data, CleanupRequest):
                self._handle_cleanup_request(message)
            elif isinstance(message.data, UploadTick):
                with timeit(f"handling upload request: {message.data}", min_duration=0.5):
                    self._handle_upload_tick(message)
            elif isinstance(message.data, EnterFetchingPhase):
                with timeit(f"handling start fetch request: {message.data}", min_duration=0.25):
                    self._handle_enter_fetching_phase(message)
            elif isinstance(message.data, EnterTaggingPhase):
                with timeit(f"handling start tag request: {message.data}", min_duration=0.25):
                    self._handle_enter_tagging_phase(message)
            elif isinstance(message.data, EnterCompletePhase):
                self._handle_enter_complete_phase(message)
            elif isinstance(message.data, HeartbeatTick):
                self._handle_heartbeat(message)
            else:
                logger.warning("received unknown message type", type=str(type(message.data)), request=str(message.data))
        except (BadRequestError, MissingResourceError, ForbiddenError) as e:
            logger.debug(f"rejected {type(message.data).__name__}: {e.message}")
            message.response_mailbox.put(Response(data=None, error=e))
        except Exception as e:
            logger.opt(exception=e).error("error handling message", request=str(message.data))
            message.response_mailbox.put(Response(data=None, error=e))

    def _handle_tag_request(self, message: Message):
        assert isinstance(message.data, TagRequest)
        request: TagRequest = message.data

        q = request.q
        args = request.args
    
        model_config = self._validate_args(args)
        logger.info("processing tag request", qid=q.qid)

        job = self._initialize_job(q, args.feature, args, model_config, tenant=request.tenant, log_context=request.log_context)

        # human readable id for the job (qid, feature, stream)
        jobid = job.get_id()
        if jobid in self.jobstore.active_jobs:
            message.response_mailbox.put(Response(data=TagStartResult(job_id=jobid, started=False, message=f"A job with params {jobid} is already running"), error=None))
        else:
            # the container starts right away so the job holds its resources while it fetches
            job.state.taghandle = self.system_tagger.start(job.state.container, log_context={"model": job.args.feature}, finished=job.state.tagging_done)
            self.jobstore.active_jobs[jobid] = job
            self._spawn(self._await_tagging, job)

            self._submit_async(EnterFetchingPhase(job_id=jobid))

            message.response_mailbox.put(Response(data=TagStartResult(job_id=jobid, started=True, message="Job started successfully"), error=None))

    def _initialize_job(self, q: Content, feature: str, args: TagArgs, model_config: ModelConfig, tenant: str, log_context: dict) -> TagJob:
        """
        Initialize the starting state for a job and important context for its runtime
        """

        is_live = isinstance(args.scope, LiveScope)

        # for user to stop the job
        stop_event = threading.Event()

        output_dir = self._output_dir_from_q(q)

        dest_q = Content(args.destination_qid or q.qid, q.token)

        ignore_sources = []
        if not args.replace:
            ignore_sources = self.source_resolver.resolve(q, feature, track_suffix=args.track_suffix)

        worker = self.fetcher.get_session(
            q, 
            DownloadRequest(
                ignore_sources=ignore_sources,
                output_dir=output_dir,
                scope=args.scope,
            ),
            stop_event
        )

        media_state = MediaState(
            downloaded=[],
            failed=[],
            worker=worker,
            output_dir=output_dir,
        )

        uploader = Uploader(
            tagstore=self.tagstore,
            vectorstore=self.vectorstores.create(args.index_qid) if args.index_qid else None,
            feature=feature,
            dest_q=dest_q,
            track_resolver=self.track_resolver,
            track_suffix=args.track_suffix,
            max_retries=self.cfg.upload_retries,
            retry_delay=self.cfg.upload_retry_delay,
            hidden=model_config.tags.hidden,
        )

        container = self.container_factory.get(ContainerRequest(
            model_id=feature,
            model_config=model_config,
            media_dir=output_dir,
            run_config=args.run_config,
            job_id=q.qid + "-" + datetime.now().strftime("%Y%m%d%H%M") + "-" + str(uuid())[0:6],
            # pass the token and qid in case they're needed for specialized use cases
            q=q,
            index_qid=args.index_qid or None,
        ))

        if is_live and args.replace:
            num_deleted = delete_tags_by_model(self.tagstore, dest_q, feature)
            logger.info("cleared existing tags for live job", model=feature, qid=dest_q.qid, batches_deleted=num_deleted)

        job = TagJob(
            state=JobState.starting(
                media_state,
                uploader,
                container=container,
            ),
            args=JobArgs(
                **args.__dict__,
                q=q,
            ),
            stop_event=stop_event,
            tenant=tenant,
            extra_log_context=log_context,
        )

        return job

    def _handle_enter_fetching_phase(self, message: Message):
        """Updates states and then starts fetching in background thread"""
        assert isinstance(message.data, EnterFetchingPhase)
        jobid = message.data.job_id

        if jobid not in self.jobstore.active_jobs:
            logger.warning("received EnterFetchingPhase for inactive job")
            message.response_mailbox.put(Response(data=None, error=None))
            return

        job = self.jobstore.active_jobs[jobid]
        logger.info("entering fetching phase")
        job.state.status = "Fetching content"

        self._spawn(self._do_fetching, job)

        message.response_mailbox.put(Response(data=None, error=None))

    def _do_fetching(self, job: TagJob) -> None:
        """Perform fetching work, then request transition to tagging phase
        
        Runs in a background thread to avoid blocking the main thread.

        If fetching fails, it retries after a delay, up to max_fetch_retries consecutive times.
        """
        with timeit("fetching work", min_duration=5.5):
            jobid = job.get_id()

            try:
                dl_res = job.state.media.worker.download()
                # reset on successful fetch
                job.state.fetch_retry_count = 0
            except Exception as e:
                if job.state.fetch_retry_count < job.args.max_fetch_retries:
                    job.state.fetch_retry_count += 1
                    retry_delay = 5
                    logger.error(
                        "Error during fetching; retrying...", 
                        error=str(e),
                        retry_count=job.state.fetch_retry_count, 
                        max_retries=job.args.max_fetch_retries
                    )
                    threading.Timer(
                        retry_delay,
                        lambda: self._submit_async(EnterFetchingPhase(job_id=jobid))
                    ).start()
                else:
                    self._request_job_end(jobid, "Failed", e)
                return

            if job.stop_event.is_set():
                return

            if job.state.container.is_content_aligned():
                for source in dl_res.sources:
                    source.offset = 0

            self._submit_async(EnterTaggingPhase(job_id=jobid, dl_result=dl_res))

    def _handle_enter_tagging_phase(self, message: Message):
        """Update state and start tagging in background thread"""
        assert isinstance(message.data, EnterTaggingPhase)
        jobid = message.data.job_id
        dl_result = message.data.dl_result

        if jobid not in self.jobstore.active_jobs:
            raise TaggerRuntimeError("Job is inactive", jobid=jobid)

        job = self.jobstore.active_jobs[jobid]

        try:
            self._process_tagging_phase(job, dl_result)
            message.response_mailbox.put(Response(data=None, error=None))
        except Exception as e:
            self._request_job_end(job.get_id(), "Failed", e)
            raise TaggerRuntimeError("Tagging phase failed", jobid=jobid) from e

    def _process_tagging_phase(self, job: TagJob, dl_res: DownloadResult) -> None:
        """Process download results and update tagging state"""
        jobid = job.get_id()
        logger.info("entering tagging phase")

        new_sources = []
        for s in dl_res.sources:
            if s.name not in job.state.media.downloaded:
                new_sources.append(s)
            else:
                logger.warning("Got a duplicate source, ignoring", source=s.name)

        job.state.media.downloaded.extend(new_sources)

        job.state.media.failed.extend(dl_res.failed)
        for src in dl_res.failed:
            job.state.warnings.append(f"Failed to download {src}")

        job.state.status = "Tagging content"

        if not job.state.media.downloaded and dl_res.done:
            if job.state.media.failed and not job.state.media.downloaded:
                self._request_job_end(
                    jobid,
                    "Failed",
                    RuntimeError(f"All {len(job.state.media.failed)} part downloads failed")
                )
                return
            # end early
            logger.info("Fetcher finished with no media, aborting the job.")
            self._submit_async(EnterCompletePhase(job_id=jobid))
            return

        if new_sources:
            self._send_media(job, new_sources)

        if dl_res.done:
            # signal to the container to stop accepting new media and shut down when done
            job.state.container.send_eof()
        else:
            self._submit_async(EnterFetchingPhase(job_id=jobid))

    def _send_media(self, job: TagJob, new_media: list[Source]) -> None:
        """
        Send the new media to the container for tagging via stdin
        """
        fps = job.state.media.worker.metadata().fps
        for s in new_media:
            # write the sidecar json file with the media's medatata
            self._write_source_metadata(s, fps)
        job.state.container.add_media([s.filepath for s in new_media])

    def _write_source_metadata(self, source: Source, fps: float | None) -> None:
        """Write a <filepath>.meta.json sidecar so the container can see where the source sits in the content."""
        path = source.filepath + ".meta.json"
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as f:
                frame_offset = round(source.offset * fps / 1000) if fps else None
                json.dump({"offset_ms": source.offset, "frame_offset": frame_offset, "abs_pts": source.pts}, f)
            os.replace(tmp, path)
        except OSError as e:
            logger.opt(exception=e).warning("failed to write source metadata", source=source.name, path=path)

    def _await_tagging(self, job: TagJob) -> None:
        try:
            self.__await_tagging(job)
        except Exception as e:
            self._request_job_end(job.get_id(), "Failed", e)

    def __await_tagging(self, job: TagJob) -> None:
        """Waits for tagging to complete, then uploads tags and requests transition to complete phase"""
        jobid = job.get_id()

        logger.info("waiting for tagging to complete")

        job.state.tagging_done.wait()

        if job.stop_event.is_set():
            logger.info("tagging was stopped via stop event")
            return

        status = self.system_tagger.status(job.state.taghandle)
        if status.status != "Completed":
            container_errors = job.state.container.errors()
            if container_errors:
                error = RuntimeError(container_errors[-1].message)
            else:
                error = status.error or RuntimeError("Container exited unsuccessfully")
            if status.status == "Failed":
                self._log_container_failure(job.state.container, status.error, container_errors)
            self._request_job_end(jobid, "Failed", error=error)
            return

        # Request transition to complete phase
        self._submit(EnterCompletePhase(job_id=jobid))

    def _log_container_failure(self, container: TagSession, reason: Exception | None, container_errors: list) -> None:
        report = [f"reason: {reason}"]
        if container_errors:
            report.append("errors reported by container:")
            report.extend(f"  {e.source_media or '-'}: {e.message}" for e in container_errors[-5:])
        try:
            tail = container.log_tail()
            report.append(f"last {len(tail)} lines of {container.cfg.logs_path}:")
            report.extend(f"  {line}" for line in tail)
        except Exception as e:
            report.append(f"could not read container logs: {e}")
        logger.error("tagging container failed\n{}", "\n".join(report), container=container.name())

    def _handle_enter_complete_phase(self, message: Message):
        """Phase 3: Update state to complete (actor thread)"""
        assert isinstance(message.data, EnterCompletePhase)
        jobid = message.data.job_id

        if jobid not in self.jobstore.active_jobs:
            # TODO: test we should hit here if we stop a job during tagging
            logger.warning("Received EnterCompletePhase for inactive job")
            message.response_mailbox.put(Response(data=None, error=None))
            return

        job = self.jobstore.active_jobs[jobid]

        logger.info("entering complete phase")

        # catch remaining tags, and end the job successfully if 
        # the upload succeeds
        if self._run_upload(job, final=True):
            self._set_stop_state(job, "Completed", None)

        message.response_mailbox.put(Response(data=None, error=None))

    def _update_batches_with_report(self, job: TagJob, status: str) -> None:
        """Persist a status report into every batch the job created."""
        metadata = job.state.media.worker.metadata()
        
        all_sources = metadata.sources
        downloaded_sources = [s.name for s in job.state.media.downloaded]

        statuses = job.state.container.progress()

        tagged_sources = self._get_tagged_sources(job.state.media.downloaded, statuses)

        uploaded_sources = job.state.uploader.get_uploaded_sources()
        
        upload_status = UploadStatus(
            all_sources=all_sources, 
            downloaded_sources=downloaded_sources, 
            tagged_sources=tagged_sources, 
            uploaded_sources=uploaded_sources
        )

        try:
            container_info = job.state.container.info()
        except Exception as e:
            logger.opt(exception=e).warning("failed to get container info")
            container_info = ContainerInfo(image_name="", annotations={})

        tag_args = TagArgs(
            feature=job.args.feature,
            run_config=job.args.run_config,
            scope=job.args.scope,
            destination_qid=job.args.destination_qid,
            index_qid=job.args.index_qid,
            replace=job.args.replace,
            track_suffix=job.args.track_suffix,
            max_fetch_retries=job.args.max_fetch_retries,
            caller_info={}
        )

        assert job.state.time_ended is not None

        report = TagContentStatusReport(
            source_qid=job.args.q.qid,
            params=tag_args,
            container=container_info,
            upload_status=upload_status,
            job_status=JobRunStatus(
                status=job.state.status, 
                time_ran=time.strftime("%Hh %Mm %Ss", time.gmtime(job.state.time_ended - job.state.time_started))
            ),
        )
        
        job.state.uploader.upload_report(report)

    def _handle_status_request(self, message: Message):
        assert isinstance(message.data, StatusRequest)
        request: StatusRequest = message.data

        active_jobs = self.jobstore.active_jobs
        inactive_jobs = self.jobstore.inactive_jobs

        jobids = {jobid for jobid in active_jobs.keys() if jobid.qid == request.qid}
        jobids |= {jobid for jobid in inactive_jobs.keys() if jobid.qid == request.qid}

        if len(jobids) == 0:
            raise MissingResourceError(f"No jobs started for {request.qid}")

        res = []
        for jid in jobids:
            job = active_jobs.get(jid) or inactive_jobs[jid]
            res.append(self._summarize_status(job))

        message.response_mailbox.put(Response(data=res, error=None))

    def _summarize_status(self, job: TagJob) -> TagStatusResult:
        state = job.state

        tagged_sources = self._get_tagged_sources(state.media.downloaded, state.container.progress())

        downloaded_sources = [s.name for s in state.media.downloaded]

        progress_ratio = state.container.progress_ratio()

        uploaded_sources = state.uploader.get_uploaded_sources()

        tagged_duration = get_duration_tagged(uploaded_sources, state.media.downloaded)

        job_status = JobStatus(
            status=state.status,
            time_started=state.time_started,
            time_ended=state.time_ended,
            total_sources=state.media.worker.metadata().sources,
            downloaded_sources=downloaded_sources,
            tagged_sources=tagged_sources,
            uploaded_sources=uploaded_sources,
            container_progress_ratio=progress_ratio,
            tagged_duration=tagged_duration,
            warnings=state.warnings,
            error=state.error
        )

        jobid = job.get_id()

        return TagStatusResult(
            status=job_status,
            model=jobid.feature,
            stream=jobid.stream,
        )

    def _handle_stop_request(self, message: Message):
        assert isinstance(message.data, StopRequest)
        request: StopRequest = message.data

        def _job_filter(jobid: JobID) -> bool:
            if jobid.qid != request.qid:
                return False
            if request.feature and jobid.feature != request.feature:
                return False
            return True

        active_jobs = self.jobstore.active_jobs
        jobids = {jobid for jobid in active_jobs.keys() 
                    if _job_filter(jobid)}

        if len(jobids) == 0:
            inactive_jobs = self.jobstore.inactive_jobs
            old_jobs = [jobid for jobid in inactive_jobs.keys() 
                        if _job_filter(jobid)]
            if old_jobs:
                raise MissingResourceError(f"Job for {request.feature} on {request.qid} is already complete")
            raise MissingResourceError(f"No job running for {request.feature} on {request.qid}")

        jobs = [active_jobs[jid] for jid in jobids]
        results = []
        for job in jobs:
            self._set_stop_state(job, request.status, request.error)
            results.append(TagStopResult(job_id=job.get_id(), message="stopping job"))

        message.response_mailbox.put(Response(data=results, error=None))

    def _handle_cleanup_request(self, message: Message):
        logger.info("Shutting down fabric tagger...")
        
        # Stop all active jobs
        active_jobs = list(self.jobstore.active_jobs.values())
        for job in active_jobs:
            self._set_stop_state(job, "Stopped", RuntimeError("Tagger worker was shutdown"))
        
        self.shutdown_signal = True
        self.heartbeat_timer.cancel()
        self.system_tagger.cleanup()

        message.response_mailbox.put(Response(data=None, error=None))

    def _handle_upload_tick(self, message: Message):
        assert isinstance(message.data, UploadTick)
        
        threading.Thread(
            target=self._upload_all_background,
            daemon=True
        ).start()
        
        message.response_mailbox.put(Response(data=None, error=None))

    def _handle_heartbeat(self, message: Message):
        assert isinstance(message.data, HeartbeatTick)
        try:
            self._log_heartbeat(message.data)
        except Exception as e:
            logger.opt(exception=e).warning("failed to log heartbeat")
        finally:
            self._schedule_heartbeat()
        message.response_mailbox.put(Response(data=None, error=None))

    def _log_heartbeat(self, tick: HeartbeatTick) -> None:
        jobs = list(self.jobstore.active_jobs.values())
        sched = self.system_tagger.summary()
        logger.info(
            "heartbeat",
            active_jobs=len(jobs),
            mailbox_size=self.mailbox.qsize(),
            actor_lag_ms=round((time.time() - tick.created_at) * 1000),
            containers_running=len(sched.running),
            containers_queued=len(sched.queued),
            gpus=f"{sched.gpus_used}/{sched.gpus_total}",
            resources_available=sched.available,
        )
        for job in jobs:
            s = self._summarize_status(job).status
            with logger.contextualize(**job.log_context()):
                logger.info(
                    "job heartbeat",
                    status=s.status,
                    running_for=f"{time.time() - s.time_started:.0f}s",
                    downloaded=f"{len(s.downloaded_sources)}/{len(s.total_sources)}",
                    tagged=len(s.tagged_sources),
                    uploaded=len(s.uploaded_sources),
                    failed_downloads=len(job.state.media.failed),
                    fetch_retries=job.state.fetch_retry_count,
                    warnings=len(s.warnings),
                )

    def _upload_all_background(self) -> None:
        """Upload tags for all jobs in background thread"""
        try:
            self._upload_all()
        except Exception as e:
            logger.opt(exception=e).error("unexpected error in uploader")
        finally:
            self._schedule_upload_tick()

    def _upload_all(self) -> None:
        """Upload tags for all jobs"""
        jobs = list(self.jobstore.active_jobs.values())

        for job in jobs:
            self._run_upload(job)

    def _set_stop_state(
        self, 
        job: TagJob,
        status: Literal["Stopped", "Failed", "Completed"],
        error: Exception | None = None
    ) -> None:
        """Sets all the necessary state and performs cleanup for a stopped/failed/completed job
        """

        with logger.contextualize(**job.log_context()):
            self.__set_stop_state(job, status, error)

    def __set_stop_state(
        self, 
        job: TagJob,
        status: Literal["Stopped", "Failed", "Completed"],
        error: Exception | None = None
    ) -> None:
        jobid = job.get_id()

        if jobid not in self.jobstore.active_jobs:
            logger.warning("Trying to set stop state for inactive job")
            return
        
        if error:
            logger.opt(exception=error).error(f"Job ended with error, setting status to {status}")

        job.state.error = str(error) if error else None

        job = self.jobstore.active_jobs[jobid]

        job.state.status = status
        job.state.time_ended = time.time()

        if job.stop_event:
            # for signalling background threads to stop
            job.stop_event.set()

        try:
            self._update_batches_with_report(job, status=status)
        except Exception as e:
            logger.opt(exception=e).error("Failed to post job report")
            job.state.warnings.append("Failed to post job report")

        self.jobstore.inactive_jobs[jobid] = job
        del self.jobstore.active_jobs[jobid]

        def cleanup():
            try:
                self.system_tagger.stop(job.state.taghandle)
            except Exception as e:
                logger.opt(exception=e).error("error stopping job")

        if job.state.taghandle:
            self._spawn(cleanup)

    def _request_job_end(
        self, 
        jobid: JobID, 
        status: Literal["Stopped", "Failed"], 
        error: Exception | None
    ) -> None:
        """Used to abort a job early in case of error.
        
        Asynchronously submits a StopRequest so that we go through the normal stop handler
        """
        request = StopRequest(
            qid=jobid.qid, 
            feature=jobid.feature, 
            status=status, 
            error=error
        )
        return self._submit_async(request)

    def _run_upload(self, job: TagJob, final: bool = False) -> bool:
        """Run upload for a job, requesting that it fail if the upload does. Returns whether it succeeded."""

        # we lock because _handle_enter_complete_phase and a thread spawned by _handle_upload_tick can run concurrently
        with self._upload_lock, logger.contextualize(**job.log_context()):
            try:
                self.__upload(job, final=final)
            except Exception as e:
                self._request_job_end(job.get_id(), "Failed", e)
                return False
        return True

    def __upload(self, job: TagJob, final: bool = False) -> None:
        if not job.state.taghandle:
            return
        with timeit("getting tags from container", min_duration=0.5):
            tags = job.state.container.new_tags()

        stream_meta = job.state.media.worker.metadata()

        # TODO: align_tags also corrects the source name which is ugly
        with timeit("aligning tags", min_duration=0.5):
            aligned_tags = align_tags(tags, job.state.media.downloaded, fps=stream_meta.fps)

        statuses = job.state.container.progress()

        tagged_sources = adjust_progress_sources(statuses, job.state.media.downloaded)

        with timeit("uploading tags", min_duration=5):
            job.state.uploader.upload(aligned_tags, [p.source_media for p in tagged_sources], final=final)

    def _output_dir_from_q(self, q: Content) -> str:
        out = os.path.join(self.cfg.media_dir, q.qid)
        os.makedirs(out, exist_ok=True)
        return out

    def _validate_args(self, args: TagArgs) -> ModelConfig:
        """Validate args and return the requested model's config (called from actor thread)"""
        modconfigs = self.model_configs.snapshot()

        feature = args.feature
        if feature not in modconfigs:
            raise MissingResourceError(
                f"Invalid feature: {feature}. Available features: {', '.join(modconfigs)}"
            )
            
        if isinstance(args.scope, AssetScope):
            modeltype = modconfigs[feature].type

            if modeltype != "frame":
                raise MissingResourceError(
                    f"{feature} is not frame-level"
                )

        return modconfigs[feature]
            
    def _get_tagged_sources(self, sources: list[Source], statuses: list[Progress]) -> list[str]:
        """Get the list of sources that have generated tags based on container progress messages""" # deduplicate sources just in case, container progress can be noisy and send duplicates
        
        tagged_sources = []
        source_by_filepath = {s.filepath: s for s in sources}

        for status in statuses:
            src = source_by_filepath.get(status.source_media)
            if src is not None:
                tagged_sources.append(src.name)
            else:
                logger.warning("got progress update for unknown source media, ignoring", source_media=status.source_media)

        return list(set(tagged_sources))